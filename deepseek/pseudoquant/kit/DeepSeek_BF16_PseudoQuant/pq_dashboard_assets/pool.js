'use strict';

// These chart definitions use common bins across records. The exponent chart
// keeps finite zeros in its denominator even though zero has no exponent.
const pooledChartKeys = new Set(['signed_hist', 'exponent_hist', 'significand_hist']);

function addPooledHistogram(groups, key, record, chart) {
  if (!pooledChartKeys.has(key) || record.kind !== 'raw') {
    throw new Error('该图不支持按元素数合并');
  }
  const finite = record.metrics.finite_count;
  const zero = record.metrics.zero_count;
  if (key === 'significand_hist' && (!Number.isSafeInteger(zero) || zero < 0 || zero > finite)) {
    throw new Error('有效数直方图缺少零值计数');
  }
  const den = key === 'significand_hist' ? finite - zero : finite;
  if (!Number.isSafeInteger(finite) || !Number.isSafeInteger(den) || den < 0 || den > finite) {
    throw new Error('记录缺少有效直方图分母');
  }
  if (!Array.isArray(chart?.x) || !Array.isArray(chart.y) || chart.x.length !== chart.y.length) {
    throw new Error('图表坐标不完整');
  }
  const counts = new Map();
  for (let i = 0; i < chart.x.length; i++) {
    const x = chart.x[i], probability = chart.y[i];
    if (!Number.isFinite(x) || !Number.isFinite(probability) || probability < 0 || probability > 1) {
      throw new Error('直方图包含无效频率或分箱');
    }
    // These probabilities are count / denominator in binary64. Restore
    // integer counts before summing to avoid bias from unequal tensor sizes.
    counts.set(x, (counts.get(x) || 0) + Math.round(probability * den));
  }
  const dims = [record.run,record.role,record.direction,record.boundary,record.quant_part];
  const run = JSON.stringify(dims);
  const caption = dims.filter(x => x != null).join(' · ');
  const group = groups.get(run) || {run, caption, bins:new Map(), finite:0, denominator:0, tensors:0,
    xlabel:chart.xlabel || '', ylabel:chart.ylabel || ''};
  if (!Number.isSafeInteger(group.finite + finite)) throw new Error('合并计数超出精确整数范围');
  group.finite += finite;
  group.denominator += den;
  group.tensors++;
  for (const [x, count] of counts) group.bins.set(x, (group.bins.get(x) || 0) + count);
  groups.set(run, group);
}

function finishPooledHistograms(groups, key) {
  const coordinates = new Set();
  for (const group of groups.values()) for (const x of group.bins.keys()) coordinates.add(x);
  const bins = [...coordinates].sort((a,b) => a - b);
  const count = n => n.toLocaleString('en-US');
  return [...groups.values()].sort((a,b) => a.run.localeCompare(b.run)).map(group => {
    const id = `pooled:${group.run}`;
    const denominator = key === 'significand_hist' ? `，非零分母 ${count(group.denominator)}` : '';
    return {
      id, label:`${group.caption} 合并 · ${count(group.tensors)} 个张量 · 有限元素 ${count(group.finite)}${denominator}`,
      points:bins.map(x => ({x, y:group.denominator ? (group.bins.get(x) || 0) / group.denominator : null,
        id, binCount:group.bins.get(x) || 0})), xlabel:group.xlabel, ylabel:group.ylabel, histKey:key,
      pooledTensors:group.tensors, pooledFinite:group.finite, pooledDenominator:group.denominator,
      annotations:[], dots:false
    };
  });
}
