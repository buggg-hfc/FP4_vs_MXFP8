"""Open a 25,000-record dashboard index and exercise its JavaScript selection paths."""
import shutil
import subprocess
import tempfile
import unittest

from deepseek_numeric.dashboard import render_dashboard


def sample_rows():
    metrics = {f'format_metric_{i}': i for i in range(50)}
    metrics.update(finite_count=4, zero_count=0, std=1)
    bulky = {'route_index': ['routing-evidence-only'] * 256}
    for run, n in [('bf16', 10000), ('mxfp8', 10000), ('paired', 5000)]:
        for i in range(n):
            pair = run == 'paired'
            key = f'{run}_{i}'
            row = dict(id=key, kind='pair' if pair else 'raw', run=run, role='W',
                       step=1 + i % 3, rank=i % 8, layer=i % 10, expert=i % 64,
                       phase='forward', consumer_role='fprop', component='gate_up', shape=[2, 2],
                       path='module/weight.pt', identity_evidence=bulky, metrics=metrics,
                       chart_keys=['histogram_ref_prob', 'histogram_candidate_prob'] if pair
                       else ['signed_hist'], chart_js=f'charts/{key}.js')
            if pair:
                row.update(ref_id=f'bf16_{i}', estimate_id=f'mxfp8_{i}')
            yield row


@unittest.skipUnless(shutil.which('node'), 'Node is needed for browser-side tests')
class DashboardScale(unittest.TestCase):
    def test_select_all_and_page_plot(self):
        with tempfile.TemporaryDirectory() as temp:
            output = render_dashboard(temp, sample_rows())
            page = output.read_text()
            self.assertLess(output.stat().st_size, 11 * 1024**2)
            self.assertNotIn('routing-evidence-only', page)
            self.assertEqual(page.count('"format_metric_49"'), 1)
            subprocess.run(['node', '-', str(output)], input=HARNESS, text=True, check=True)


HARNESS = r"""
const assert = require('node:assert/strict');
const html = require('node:fs').readFileSync(process.argv[2], 'utf8');
class Element {
  constructor() {
    this.children = []; this.value = ''; this.checked = false; this.hidden = false;
    this.dataset = {}; this.style = {}; this.clientWidth = 900; this.clientHeight = 320;
  }
  append(...x) { this.children.push(...x); }
  prepend(...x) { this.children.unshift(...x); }
  add(option) { if (!this.children.length)this.value = option.value; this.append(option); }
  replaceChildren(...x) { this.children = x; this.value = ''; }
  setAttribute() {} setAttributeNS() {} remove() {}
  child() { const el = new Element(); this.append(el); return el; }
  createTHead() { return this.child(); } createTBody() { return this.child(); }
  insertRow() { return this.child(); } insertCell() { return this.child(); }
}
const elements = new Map();
const document = {
  getElementById(id) {
    if (!elements.has(id))elements.set(id, new Element());
    return elements.get(id);
  },
  createElement: () => new Element(), createElementNS: () => new Element(),
  createDocumentFragment: () => new Element(),
};
const window = {addEventListener() {}};
function Option(label, value) { this.value = value; }
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
document.getElementById('reportData').textContent = scripts[0];
document.getElementById('axisDim').value = 'record';
const tiny = {x:[-1,1], y:[.25,.75]};
let loaded = 0;
document.head = {append(script) {
  const id = script.src.split('/').pop().replace(/\.js$/, '');
  ++loaded;
  window.DSN_CHARTS[id] = {signed_hist:tiny, histogram_ref_prob:tiny, histogram_candidate_prob:tiny};
  queueMicrotask(script.onload);
}};
const exercise = `
(async () => {
  const idle = () => new Promise(resolve => setImmediate(resolve));
  await idle();
  assert.equal(rows.length,25000);
  assert.deepEqual(selected.map(r => r.id), ['bf16_0','mxfp8_0','bf16_1','mxfp8_1']);
  assert.equal(rows[0].metrics.format_metric_49,49);
  assert.deepEqual(rows[0].shape,[2,2]);
  state.kind = 'all';
  refresh(true);
  $('pickAll').onclick();
  await idle();
  assert.equal(selected.length,25000);
  assert.ok($('poolRuns').checked);
  assert.deepEqual(lastPlot.traces.map(t => [t.id,t.pooledTensors,t.pooledFinite,t.points[0].binCount]),
                   [['pooled:bf16',10000,40000,10000],['pooled:mxfp8',10000,40000,10000]]);
  assert.ok(Object.keys(window.DSN_CHARTS).length <= 8);
  $('summaries').open = true;
  renderSummary();
  assert.ok($('summaryPageInfo').textContent.includes('25,000'));
  assert.equal($('summaryBody').children[0].children[1].children.length,64);
  $('tabs').children.find(t => t.dataset.kind === 'pair').onclick();
  await idle();
  assert.equal(state.chart,'pair_hist_overlay');
  assert.equal(currentTraces.length,128);
  assert.equal(currentTraces[1].id,'paired_0');
  $('plotNext').onclick();
  await idle();
  assert.equal(currentTraces[0].id,'paired_64');
  assert.ok($('plotPageInfo').textContent.includes('5,000'));
  assert.ok(loaded < 21000);
  setMode('trend');
  await idle();
  assert.equal(currentTraces.length,64);
  state.filters.layer = new Set(['5']);
  state.filters.expert = new Set(['5']);
  refresh(true);
  await idle();
  assert.ok(selected.length > 0 && selected.every(r => r.layer===5 && r.expert===5));
})().catch(e => { console.error(e); process.exitCode=1; });
`;
eval(scripts.at(-1) + exercise);
"""


if __name__ == '__main__':
    unittest.main()
