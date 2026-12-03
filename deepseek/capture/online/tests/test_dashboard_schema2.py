"""Exercise the actual browser-side trend grouping with schema-2 dimensions."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from deepseek_numeric.runmetrics import report_records


@unittest.skipUnless(shutil.which("node"), "Node is needed for browser-side tests")
class DashboardSchema2(unittest.TestCase):
    def test_trends_and_loss_guides(self):
        js = (Path(__file__).resolve().parents[1] / "deepseek_numeric/dashboard_assets/app.js").read_text()
        # Skip initial DOM painting in this logic-level regression.
        js = js[:js.index("if (rows.some(r => r.kind === 'raw')) state.kind = 'raw';")]
        data = report_records("accuracy_result.json", {
            "steps": 2, "threshold_pct": 0.5, "mean_absolute_relative_loss_error_pct": 0.6,
            "per_step_relative_error_pct": [0.3, 0.9], "status": "FAIL"})
        bootstrap = ("const data=" + json.dumps(data) + ";\n" +
                     "const window={addEventListener(){}}; const document={getElementById(key) {"
                     "return key==='reportData' ? {textContent:JSON.stringify(data)} : {};}};\n")
        checks = r"""
const assert = require('node:assert/strict');
assert.ok(dims.phase && dims.consumer_role && dims.scale_layout);
const observed = trends(rows, 'per_step_relative_error_pct', 'step');
assert.equal(observed.length,3);
assert.deepEqual(observed[0].points.map(p=>p.y),[.3,.9]);
assert.deepEqual(observed.slice(1).map(t=>[t.guide,t.metricKey,t.points.map(p=>p.y)]),
  [[true,'mean_absolute_relative_loss_error_pct',[.6,.6]], [true,'threshold_pct',[.5,.5]]]);
const r={run:'bf16',kind:'raw',role:'W',phase:'backward',step:1,metrics:{std:1}};
const traces=trends([{...r,id:'a',consumer_role:'wgrad'},{...r,id:'b',consumer_role:'dgrad'}], 'std', 'step');
assert.equal(traces.length,2);
assert.ok(traces[0].label.includes('wgrad'));
assert.ok(traces[1].label.includes('dgrad'));
assert.ok(labelOf({...r,id:'a',consumer_role:'wgrad'}).includes('消费 wgrad'));
const base={...r,kind:'temporal'};
const cohorts=trends([{...base,temporal_series:'cohort1'}, {...base,temporal_series:'cohort2'}], 'std', 'step');
assert.equal(cohorts.length,2);
assert.ok(cohorts[0].label.includes('cohort1'));
"""
        subprocess.run(["node", "-"], input=bootstrap + js + checks, text=True, check=True)


if __name__ == "__main__":
    unittest.main()
