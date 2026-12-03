"""Exercise the same pooling functions that run in the downloaded HTML."""
from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which('node'), 'Node.js is used only to test browser-side code')
class PoolViews(unittest.TestCase):
    def test_shared_bins_denominators_and_separate_runs(self):
        pool = Path(__file__).resolve().parents[1] / 'deepseek_numeric/dashboard_assets/pool.js'
        script = pool.read_text(encoding='utf-8') + r'''
const assert = require('node:assert/strict');
function row(run, finite_count, zero_count) {
  return {run, kind:'raw', metrics:{finite_count, zero_count}};
}
let g = new Map();
addPooledHistogram(g, 'signed_hist', row('bf16', 2, 0), {x:[1], y:[1]});
addPooledHistogram(g, 'signed_hist', row('bf16', 8, 2), {x:[0,2], y:[.25,.75]});
addPooledHistogram(g, 'signed_hist', row('mxfp8', 4, 0), {x:[2,3], y:[.25,.75]});
let [bf, mx] = finishPooledHistograms(g, 'signed_hist');
assert.deepEqual(bf.points.map(p => p.x), [0,1,2,3]);
assert.deepEqual(bf.points.map(p => p.y), [.2,.2,.6,0]);
assert.deepEqual(mx.points.map(p => p.y), [0,0,.25,.75]);
assert.equal(bf.pooledFinite, 10);
assert.equal(bf.pooledTensors, 2);
assert.equal(mx.pooledTensors, 1);
g = new Map();
addPooledHistogram(g,'exponent_hist',row('bf16',8,6),{x:[-1],y:[.25]});
addPooledHistogram(g,'exponent_hist',row('bf16',2,0),{x:[1],y:[1]});
assert.deepEqual(finishPooledHistograms(g,'exponent_hist')[0].points.map(p=>p.y),[.2,.2]);
g = new Map();
addPooledHistogram(g,'significand_hist',row('bf16',8,6),{x:[1],y:[1]});
addPooledHistogram(g,'significand_hist',row('bf16',2,0),{x:[1.125],y:[1]});
addPooledHistogram(g,'significand_hist',row('bf16',4,4),{x:[1,1.125],y:[0,0]});
const sig=finishPooledHistograms(g,'significand_hist')[0];
assert.equal(sig.pooledDenominator,4);
assert.equal(sig.pooledFinite,14);
assert.deepEqual(sig.points.map(p=>p.y),[.5,.5]);
assert.throws(()=>addPooledHistogram(g,'abs_quantiles',row('a',2,0),{x:[50],y:[1]}));
assert.throws(()=>addPooledHistogram(g,'significand_hist',row('a',2,null),{x:[1],y:[1]}));
'''
        subprocess.run(['node', '-'], input=script, text=True, check=True)
