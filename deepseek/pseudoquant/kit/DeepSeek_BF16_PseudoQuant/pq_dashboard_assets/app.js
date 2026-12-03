'use strict';
const $ = id => document.getElementById(id);
const rows = await loadScopeIndex();
window.DSN_CHARTS = Object.create(null);
const kinds = {all: '全部', raw: '数值分布', pair: '单步误差', temporal: '逐坐标累计误差', observed: '训练与评测记录'};
const dims = {
  run: '数值方案',
  direction: 'GEMM 方向',
  boundary: '计算边界',
  quant_part: '操作数分量',
  step: 'Step',
  layer: '层',
  component: '组件',
  role: '张量角色',
  phase: '阶段',
  consumer_role: '消费算子角色',
  ref_consumer_role: 'BF16 配对消费角色',
  scale_layout: 'Scale 布局',
  rank: 'Rank',
  expert: '专家',
  microbatch: 'Microbatch',
  dtype: '分析值类型',
  representation: '数值来源',
  source_dtype: '存储类型'
};
const chartNames = {
  signed_hist: '有符号数值直方图',
  std_hist: '按标准差归一的直方图',
  exponent_hist: '二进制指数分布',
  abs_tail: '绝对值尾部概率',
  abs_quantiles: '绝对值分位数',
  significand_hist: '有效数分布',
  error_signed_hist: '有符号误差直方图',
  error_abs_hist: '绝对误差直方图',
  error_rel_hist: '相对误差直方图',
  error_ulp_hist: 'BF16 ULP 误差直方图',
  error_sign_counts: '符号类别',
  segment_rel_l2: '分段相对 L2',
  segment_signed_mean: '分段有符号误差均值',
  segment_abs_mean: '分段绝对误差均值',
  segment_kl: '分段 KL 散度',
  histogram_ref_prob: 'BF16 参考直方图概率',
  histogram_candidate_prob: '对比值直方图概率'
};
const metricNames = {
  numel: '元素数',
  finite_count: '有限值数',
  nan_count: 'NaN 数',
  posinf_count: '+Inf 数',
  neginf_count: '−Inf 数',
  zero_count: '零值数',
  zero_fraction: '零值比例',
  positive_count: '正值数',
  negative_count: '负值数',
  min: '最小值',
  max: '最大值',
  abs_max: '|max|（绝对值最大值）',
  mean: '均值',
  abs_mean: '绝对值均值',
  std: '标准差',
  rms: 'RMS',
  skewness: '偏度',
  kurtosis: '峰度 Pearson',
  excess_kurtosis: '超额峰度',
  abs_p50: '|x| P50',
  abs_p90: '|x| P90',
  abs_p95: '|x| P95',
  abs_p99: '|x| P99',
  abs_p99_9: '|x| P99.9',
  abs_p99_99: '|x| P99.99',
  abs_max_over_p99_9: 'max|x| / |x| P99.9',
  signed_p0_1: '有符号 P0.1',
  signed_p1: '有符号 P1',
  signed_p50: '有符号 P50',
  signed_p99: '有符号 P99',
  signed_p99_9: '有符号 P99.9',
  max_over_signed_p99_9: '最大值 / 有符号 P99.9',
  quantile_method: '分位数算法',
  quantile_n: '分位数样本数',
  paired_count: '配对元素数',
  paired_finite_count: '有效配对数',
  signed_mean: '有符号误差均值',
  signed_std: '有符号误差标准差',
  rel_mean: '相对误差均值',
  rel_max: '最大相对误差',
  rel_l2: '相对 L2',
  ulp_mean: 'BF16 ULP 均值',
  ulp_max: 'BF16 ULP 最大值',
  var_retention: '方差留存率',
  corr_ref_delta: '参考与误差相关系数',
  corr_sign_ref_delta: '参考符号与误差相关系数',
  hist_kl: '直方图 KL（参考 ∥ 方案）',
  hist_kl_reverse: '直方图 KL（方案 ∥ 参考）',
  hist_kl_jeffreys: '对称直方图散度',
  relative_mae: '平均绝对相对误差',
  mae: '平均绝对误差',
  variance_retention: '方差留存率',
  r_perp: '正交误差相对 L2',
  next_token_kl: 'Next-token KL',
  per_step_relative_error_pct: '逐步 loss 相对偏差 (%)',
  mean_absolute_relative_loss_error_pct: '全程 loss 平均绝对相对偏差 (%)',
  threshold_pct: '全程 loss 平均偏差门槛 (%)'
};
const cn = new Intl.Collator('zh-CN', {numeric: true});
const shortNumber = new Intl.NumberFormat('en-US', {maximumSignificantDigits: 5});
const countFmt = new Intl.NumberFormat('en-US');

function fmt(v) {
  if (typeof v !== 'number')return v == null ? '—': String(v);
  if (!Number.isFinite(v))return '—';
  const a = Math.abs(v);
  return a &&(a < .001 || a >= 1e7) ? v.toExponential(3).replace('e+', 'e'): shortNumber.format(v);
}
const present = v => v !== '' && v != null;
const facetValue = v => present(v) ? String(v): '（未记录）';
const numeric = v => typeof v === 'number' && Number.isFinite(v);
const asText =(tag, content, cls) => {
  const el = document.createElement(tag);
  el.textContent = content;
  if (cls)el.className = cls;
  return el;
};
const byKeys =(keys, preferred) =>[...new Set([...preferred.filter(k => keys.has(k)), ...[...keys].sort(cn.compare)])];
const nameFor =(key, mapping) => mapping[key] || key;
const titleFor =(key, mapping) => mapping[key] ? `${mapping[key]} · ${key}`: key;
const chartKeys = r => {
  const ks = r.chart_keys || Object.keys(r.charts || {});
  return ks.includes('histogram_ref_prob') && ks.includes('histogram_candidate_prob') ?[...ks, 'pair_hist_overlay']: ks;
};
const state = {
  kind: 'all',
  query: '',
  filters: {},
  auto: true,
  selected: new Set(),
  page: 0,
  size: 20,
  mode: 'dist',
  chart: null,
  metric: null,
  columns: null
};
let filtered = rows, selected =[], currentTraces =[], lastPlot = null, renderVersion = 0;
const allMetrics = new Set(), numericMetrics = new Set();
for (const r of rows) {
  for (const k in r.metrics) {
    allMetrics.add(k);
    if (numeric(r.metrics[k]))numericMetrics.add(k);
  }
}
const preferredCols =[
  'numel',
  'std',
  'abs_max',
  'abs_p99_9',
  'abs_max_over_p99_9',
  'zero_fraction',
  'kurtosis',
  'paired_finite_count',
  'rel_l2',
  'ulp_mean',
  'signed_mean',
  'hist_kl','temporal_sum_mean','temporal_sum_rms','temporal_sum_min','temporal_sum_max','temporal_sum_std'
];
const metricOrder = byKeys(allMetrics, preferredCols);
const filterDefs = {};

function makeFilters() {
  for (const[key, caption] of Object.entries(dims)) {
    const freq = new Map();
    for (const r of rows) {
      const v = facetValue(r[key]);
      freq.set(v,(freq.get(v) || 0) + 1);
    }
    if (!freq.size ||(freq.size === 1 && freq.has('（未记录）')))continue;
    state.filters[key] = new Set();
    const facet = document.createElement('details');
    facet.className = 'facet';
    const summary = asText('summary', caption), count = asText('small', '');
    summary.append(count);
    facet.append(summary);
    const body = asText('div', '', 'facetBody'), opts = asText('div', '', 'sideOptions');
    body.append(opts);
    const search = document.createElement('input');
    if (freq.size > 12) {
      search.type = 'search';
      search.placeholder = '查找选项';
      search.className = 'filterSearch';
      body.prepend(search);
    }
    facet.append(body);
    $('filters').append(facet);
    const sorted =[...freq.keys()].sort(cn.compare);
    let drawn = false;
    function paint() {
      drawn = true;
      opts.replaceChildren();
      const q = search.value.toLowerCase();
      for (const v of sorted) {
        if (q && !v.toLowerCase().includes(q))continue;
        const label = document.createElement('label'), input = document.createElement('input');
        input.type = 'checkbox';
        input.checked = state.filters[key].has(v);
        input.onchange =() => {
          if (input.checked)state.filters[key].add(v); else state.filters[key].delete(v);
          updateBadge();
          refresh(true);
        };
        label.append(input, asText('span', v), asText('small', countFmt.format(freq.get(v))));
        opts.append(label);
      }
    }
    function updateBadge() {
      const n = state.filters[key].size;
      count.textContent = n ? `${n} / ${freq.size}`: `${freq.size}`;
      count.className = n ? 'active': '';
    }
    facet.ontoggle =() => {
      if (facet.open && !drawn)paint();
    };
    search.oninput = paint;
    updateBadge();
    filterDefs[key] =() => {
      search.value = '';
      updateBadge();
      if (drawn)paint();
    };
  }
}

function labelOf(r) {
  const p =[
    r.run,
    r.kind === 'temporal' ? '累计': null,
    r.direction, r.boundary, r.quant_part,
    present(r.step) ? `s${r.step}`: null,
    present(r.rank) ? `r${r.rank}`: null,
    present(r.layer) ? `L${r.layer}`: null,
    r.component,
    r.role,
    r.phase,
    present(r.ref_consumer_role) && present(r.estimate_consumer_role) && r.ref_consumer_role !== r.estimate_consumer_role
      ? `消费 BF16 ${r.ref_consumer_role} / ${r.run} ${r.estimate_consumer_role}`
      : (present(r.consumer_role) ? `消费 ${r.consumer_role}` : null),
    present(r.expert) ? `e${r.expert}`: null,
    present(r.microbatch) ? `mb${r.microbatch}`: null
  ].filter(present);
  return p.join(' · ') || r.name || r.id;
}

function matching() {
  const query = state.query.trim().toLowerCase();
  const filters = Object.entries(state.filters).filter(([, values]) => values.size);
  const key = $('filterMetric').value;
  const lower = $('lower').value === '' ? null : Number($('lower').value);
  const upper = $('upper').value === '' ? null : Number($('upper').value);
  const matches = rows.filter(r => {
    if (state.kind !== 'all' && r.kind !== state.kind) return false;
    if (filters.some(([k, values]) => !values.has(facetValue(r[k])))) return false;
    if (key && (lower !== null || upper !== null)) {
      const v = (r.metrics || {})[key];
      if (!numeric(v) || (lower !== null && v < lower) || (upper !== null && v > upper)) return false;
    }
    if (!query)return true;
    const fields = [r.run,r.direction,r.boundary,r.quant_part,r.id,r.name, r.component, r.role, r.phase, r.consumer_role, r.ref_consumer_role, r.scale_layout, r.path, r.source, r.estimate_path];
    return fields.some(v => present(v) && String(v).toLowerCase().includes(query));
  });
  const order = $('sortDir').value;
  if (key && (order === 'asc' || order === 'desc')) {
    matches.sort((a, b) => {
      const av = (a.metrics || {})[key], bv = (b.metrics || {})[key];
      if (!numeric(av)) return numeric(bv) ? 1 : 0;
      if (!numeric(bv)) return -1;
      return order === 'desc' ? bv - av : av - bv;
    });
  }
  return matches;
}

function makeMetricFilter() {
  const selector = $('filterMetric');
  selector.add(new Option('选择指标', ''));
  for (const key of byKeys(numericMetrics, preferredCols)) {
    const option = new Option(nameFor(key, metricNames), key);
    option.title = key;
    selector.add(option);
  }
  for (const id of ['filterMetric','lower','upper','sortDir']) $(id).onchange = () => refresh(true);
}

function getTabs() {
  const counts = {all: rows.length};
  for (const r of rows)counts[r.kind] =(counts[r.kind] || 0) + 1;
  for (const[key, caption] of Object.entries(kinds)) {
    if (key !== 'all' && !counts[key])continue;
    const b = asText('button', caption);
    b.dataset.kind = key;
    b.append(asText('small', countFmt.format(counts[key] || 0)));
    b.onclick =() => {
      state.kind = key;
      if (key === 'pair')state.chart = 'pair_hist_overlay';
      if (['temporal', 'observed'].includes(key))state.mode = 'trend'; else if (['raw', 'pair'].includes(key))state.mode = 'dist';
      if (key === 'temporal') {
        state.metric = 'temporal_sum_mean';
        $('axisDim').value = 'step';
      }
      if (key === 'observed' && hasLossReport) {
        state.metric = 'per_step_relative_error_pct';
        $('axisDim').value = 'step';
      }
      refresh(true);
    };
    $('tabs').append(b);
  }
}

function options(select, choices, current, texts) {
  select.replaceChildren();
  for (const key of choices) {
    const opt = new Option(nameFor(key, texts), key);
    opt.title = titleFor(key, texts);
    select.add(opt);
  }
  if (choices.includes(current))select.value = current;
  return select.value || null;
}

function setSelectors() {
  const dist = state.mode === 'dist';
  $('distribution').setAttribute('aria-pressed', dist);
  $('trend').setAttribute('aria-pressed', !dist);
  $('dimControl').hidden = dist;
  $('plotLabel').textContent = dist ? '图形': '指标';
  const keys = new Set();
  for (const r of selected) {
    for (const k of dist ? chartKeys(r): Object.keys(r.metrics || {}).filter(k => numeric(r.metrics[k])))keys.add(k);
  }
  const pool = byKeys(keys, dist ? Object.keys(chartNames): preferredCols);
  const prop = dist ? 'chart': 'metric';
  state[prop] = options($('seriesType'), pool, state[prop], dist ? chartNames: metricNames);
  updatePlotControls();
}

function updatePlotControls() {
  const supported = state.mode === 'dist' && pooledChartKeys.has(state.chart) && selected.every(r => r.kind === 'raw');
  if (!supported) $('poolRuns').checked = false;
  $('poolControl').hidden = !supported;
  $('poolRuns').disabled = !supported;
  $('annotControl').hidden = !(state.mode === 'dist' && state.chart === 'signed_hist' && !$('poolRuns').checked);
}

const hasLossReport = rows.some(r => present(r.report_series));
const lossSummaries = new Map(rows.filter(r => r.report_series && r.step == null).map(r => [r.report_series, r]));

function updateChosen() {
  if (!state.auto) {
    selected = filtered.filter(r => state.selected.has(r.id));
    return;
  }
  const loss = state.kind === 'observed' && hasLossReport ? filtered.filter(r => r.report_series) : [];
  if (loss.length) { selected = loss; return; }
  if (!filtered.length) { selected = []; return; }
  const temporal = state.kind === 'temporal';
  const anchor = (temporal && filtered.find(r => r.role === 'dW')) || filtered[0];
  const matchFields = ['kind','layer','rank','role','component','expert','microbatch','direction','boundary','phase','consumer_role'];
  if (!temporal) matchFields.push('step');
  const matches = filtered.filter(r => matchFields.every(k => r[k] === anchor[k]));
  const pick = new Map();
  const order = ['output','reference','effective','main','residual'];
  for (const r of matches) {
    const key = JSON.stringify([r.run, r.step]);
    const previous = pick.get(key);
    if (!previous || order.indexOf(r.quant_part) < order.indexOf(previous.quant_part)) pick.set(key, r);
  }
  selected = [...pick.values()];
}

function refresh(resetPage = false) {
  plotPage = summaryPage = 0;
  if (resetPage)state.page = 0;
  filtered = matching();
  state.page = Math.min(state.page, Math.max(0, Math.ceil(filtered.length / state.size) - 1));
  updateChosen();
  for (const b of $('tabs').children)b.setAttribute('aria-pressed', b.dataset.kind === state.kind);
  $('scope').textContent = `筛选命中 ${countFmt.format(filtered.length)} 条记录，已选 ${countFmt.format(selected.length)} 条参与对比。`;
  const autoLabel = state.kind === 'observed' && selected.some(r => r.report_series)
    ? '自动选取筛选范围内的 loss 偏差报告记录。'
    : state.kind === 'temporal' ? '自动比较同一位置各方案的累计采样点。'
    : '自动比较同一位置各方案的数值，勾选表格记录可更改。';
  $('selectionNote').textContent = state.auto ? autoLabel : `手动选择 · 当前筛选内 ${countFmt.format(selected.length)} 条`;
  setSelectors();
  drawTable();
  renderSummary();
  drawPlot();
}

function manual() {
  if (state.auto) {
    state.selected = new Set(selected.map(r => r.id));
    state.auto = false;
  }
}

function buildColumns() {
  state.columns = new Set(metricOrder.filter(k => preferredCols.includes(k)));
  if (!state.columns.size)metricOrder.slice(0, 5).forEach(k => state.columns.add(k));
  const frag = document.createDocumentFragment();
  for (const k of metricOrder) {
    const l = document.createElement('label'), c = document.createElement('input');
    c.type = 'checkbox';
    c.checked = state.columns.has(k);
    c.onchange =() => {
      if (c.checked)state.columns.add(k); else state.columns.delete(k);
      drawTable();
    };
    l.title = k;
    l.append(c, asText('span', nameFor(k, metricNames)));
    frag.append(l);
  }
  $('colOptions').append(frag);
}

function drawTable() {
  const table = $('recordsTable');
  table.replaceChildren();
  const metrics = metricOrder.filter(k => state.columns.has(k)), thisPage = filtered.slice(state.page * state.size,(state.page + 1) * state.size), ids = new Set(selected.map(r => r.id));
  const metadata =[
    ['run', '方案'],
    ['direction', 'GEMM 方向'],
    ['boundary', '计算边界'],
    ['quant_part', '分量'],
    ['kind', '记录类型'],
    ['step', 'Step'],
    ['rank', 'Rank'],
    ['layer', '层'],
    ['component', '组件'],
    ['role', '角色'],
    ['phase', '阶段'],
    ['consumer_role', '消费算子角色'],
    ['ref_consumer_role', 'BF16 配对消费角色'],
    ['scale_layout', 'Scale 布局'],
    ['expert', '专家'],
    ['microbatch', 'MB'],
    ['name', '张量名'],
    ['dtype', 'dtype'],
    ['shape', '形状']
  ].filter(([k]) =>['kind', 'name'].includes(k) || rows.some(r => present(r[k])));
  const head = table.createTHead().insertRow();
  head.append(asText('th', '对比'));
  for (const[, label] of metadata)head.append(asText('th', label));
  for (const key of metrics) {
    const th = asText('th', nameFor(key, metricNames), 'num');
    th.title = key;
    head.append(th);
  }
  const body = table.createTBody();
  for (const r of thisPage) {
    const tr = body.insertRow(), c = document.createElement('input');
    c.type = 'checkbox';
    c.checked = ids.has(r.id);
    c.setAttribute('aria-label', '选择 ' + labelOf(r));
    c.onchange =() => {
      manual();
      if (c.checked)state.selected.add(r.id); else state.selected.delete(r.id);
      refresh();
    };
    tr.insertCell().append(c);
    if (c.checked)tr.className = 'picked';
    for (const[key] of metadata) {
      let v = r[key];
      if (key === 'kind')v = kinds[v] || v;
      if (Array.isArray(v))v = v.join(' × ');
      const cell = tr.insertCell();
      cell.textContent = present(v) ? String(v): '—';
      cell.title = key === 'name' ? `${v||''} · ${r.id}`: cell.textContent;
      if (key === 'name')cell.className = 'name';
    }
    for (const key of metrics) {
      const td = tr.insertCell();
      td.className = 'num';
      const v =(r.metrics || {})[key];
      td.textContent = fmt(v);
      if (present(v))td.title = String(v);
    }
  }
  if (!thisPage.length) {
    const c = body.insertRow().insertCell();
    c.className = 'noRows';
    c.colSpan = 1 + metadata.length + metrics.length;
    c.textContent = '没有符合条件的记录。';
  }
  const n = Math.max(1, Math.ceil(filtered.length / state.size));
  $('pageInfo').textContent = `第 ${state.page+1} / ${n} 页`;
  $('prev').disabled = state.page === 0;
  $('next').disabled = state.page + 1 >= n;
  $('tableCount').textContent = countFmt.format(filtered.length);
}
Object.assign(chartNames, {
  mx_element_code_hist: 'FP8 元素码字占比',
  mx_scale_code_hist: 'E8M0 尺度码字占比',
  mx_scale_exponent_hist: '有效块尺度的指数分布',
  pair_hist_overlay: '同源 BF16 参考与方案值直方图',
  block32_peak_energy_hist: '32 元素组内的峰值能量占比',
  outlier_channels: '离群值最多的通道',
  segment_count: '幅值分段元素数',
  rank_band_signed_mean: '按参考幅值排名的误差均值',
  rank_band_error_sum: '按参考幅值排名的误差和',
  rank_band_count: '幅值排名分组元素数',
  rank_band_mae:'按参考幅值排名的 MAE',
  rank_band_relative_mae:'按参考幅值排名的平均相对误差',
  rank_band_ulp_mean:'按参考幅值排名的平均 ULP 误差',
  rank_band_variance_retention:'按参考幅值排名的方差留存率'
});
Object.assign(metricNames, {
  mx_code_count: '元素码字数',
  mx_code_zero_count: '零元素码字数',
  mx_code_nan_count: 'NaN 元素码字数',
  mx_code_inf_count: 'Inf 元素码字数',
  mx_code_maxfinite_count: '最大有限幅值码字数',
  mx_code_maxfinite_fraction: '最大有限幅值码字比例',
  mx_scale_logical_groups: '实际 scale 组数',
  mx_scale_padding_slots: 'scale 填充槽位数',
  mx_scale_nan_count: 'NaN scale 数',
  mx_scale_code255_count: 'scale 码字 255 数',
  alpha: '信号方向投影 α',
  orthogonal_relative_l2: '正交误差相对 L2',
  error_sum: '有符号误差和',
  temporal_samples: '累计采样步数',
  temporal_numel: '累计张量元素数',
  temporal_valid_count: '累计有效元素数',
  temporal_excluded_count: '累计排除元素数',
  temporal_missing_expected_total: '缺少的预期采样数',
  temporal_signal_alpha: '累计信号方向投影 α',
  temporal_relative_l2: '累计相对 L2'
});
for (const[stat, label] of Object.entries({mean: '均值', min: '最小值', max: '最大值', rms: 'RMS', std: '标准差'})) {
  metricNames[`temporal_sum_${stat}`] = `累计误差 ∑Δ 的${label}`;
  metricNames[`temporal_mean_${stat}`] = `时间平均误差的${label}`;
}
for (const[key, label] of Object.entries({
  same_direction_shrink: '同向缩小',
  same_direction_equal: '同向相等',
  same_direction_expand: '同向放大',
  zeroed: '量化为零',
  sign_flip: '符号翻转'
})) {
  metricNames[key + '_count'] = label + '数';
  metricNames[key + '_rate'] = label + '率';
  chartNames['rank_band_'+key+'_rate'] = '按参考幅值排名的'+label+'率';
}
Object.assign(metricNames, {
  abs_gt_p99_9_count: '超出 |x| P99.9 的元素数',
  abs_gt_p99_9_energy_share: '尾部能量占比',
  abs_gt_3std_fraction: '|x| > 3σ 比例',
  abs_gt_6std_fraction: '|x| > 6σ 比例',
  block32_peak_energy_share_mean: '组内峰值能量占比均值',
  temporal_samples: '累计采样步数'
});
const BASECOLORS =[
  '#007c61',
  '#ca6223',
  '#3c69ab',
  '#a4477e',
  '#7b6f15',
  '#258b9a',
  '#8b5c96',
  '#a74938',
  '#648447',
  '#3c4982',
  '#856443',
  '#1a8a83'
];
const color = i => i < BASECOLORS.length ? BASECOLORS[i]: `hsl(${(i*137.508)%360},55%,40%)`;
const loading = new Map();

function loadCharts(r) {
  if (window.DSN_CHARTS[r.id])return Promise.resolve(window.DSN_CHARTS[r.id]);
  if (!r.chart_js)return Promise.resolve(r.charts || {});
  if (loading.has(r.id))return loading.get(r.id);
  const src = String(r.chart_js);
  if (/^[a-z]+:|^[/\\]|(?:^|[/\\])\.\.(?:[/\\]|$)/i.test(src))return Promise.reject(new Error('图表路径必须位于报告目录内'));
  const p = new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.onload =() => {
      s.remove();
      const charts = window.DSN_CHARTS[r.id];
      charts ? resolve(charts): reject(new Error('图表记录 ID 不匹配'));
    };
    s.onerror =() => {
      s.remove();
      reject(new Error('无法读取 ' + src));
    };
    s.src = src;
    document.head.append(s);
  });
  loading.set(r.id, p);
  p.catch (() => loading.delete(r.id));
  return p;
}

function trends(list, key, dim) {
  if (!key)return[];
  if (dim === 'record') {
    return list.flatMap((r, i) => numeric((r.metrics || {})[key]) ?[{
      id: r.id,
      label: labelOf(r),
      points:[{x: i + 1, y: r.metrics[key], id: r.id}],
      xlabel: '记录序号',
      ylabel: nameFor(key, metricNames),
      dots: true
    }]:[]);
  }
  const groups = new Map(), groupDims = ['kind', 'run','direction','boundary','quant_part', 'step', 'rank', 'layer', 'component', 'role',
    'phase', 'consumer_role', 'ref_consumer_role', 'expert', 'microbatch', 'dtype', 'scale_layout'].filter(k => k !== dim);
  for (const r of list) {
    const x = r[dim], y =(r.metrics || {})[key];
    if (!present(x) || !Number.isFinite(Number(x)) || !numeric(y))continue;
    const signature = JSON.stringify([r.report_series ?? '', (dim === 'step' && r.temporal_series) || '', ...groupDims.map(k => r[k] ?? '')]);
    if (!groups.has(signature)) {
      const labels = groupDims.filter(k => present(r[k]) && k !== 'kind').map(k => `${dims[k]||k} ${r[k]}`);
      if (r.temporal_series)labels.push(`累计序列 ${String(r.temporal_series).slice(0,12)}`);
      const caption = labels.join(' · ');
      groups.set(signature, {
        id: signature,
        label: caption || nameFor(key, metricNames),
        points:[],
        reportSeries: r.report_series,
        xlabel: dims[dim],
        ylabel: nameFor(key, metricNames),
        dots: true
      });
    }
    groups.get(signature).points.push({x: Number(x), y, id: r.id});
  }
  for (const g of groups.values()) {
    g.points.sort((a, b) => a.x - b.x);
    g.onlyDots = new Set(g.points.map(p => p.x)).size !== g.points.length;
  }
  const traces = [...groups.values()];
  if (key === 'per_step_relative_error_pct' && dim === 'step') {
    for (const series of groups.values()) {
      const summary = lossSummaries.get(series.reportSeries);
      if (!summary)continue;
      const range = [...new Set([series.points[0].x, series.points.at(-1).x])];
      for (const field of ['mean_absolute_relative_loss_error_pct', 'threshold_pct']) {
        const value = summary.metrics[field];
        if (!numeric(value))continue;
        traces.push({id: `${summary.id}/${field}`, label: `${summary.report_steps} 步 · ${metricNames[field]} ${fmt(value)}`,
                     metricKey: field, guide: true, points: range.map(x => ({x, y: value, id:summary.id})),
                     xlabel: dims.step, ylabel: metricNames[field]});
      }
    }
  }
  return traces;
}

function addAnnotations(r) {
  const keys =[['min', 'min'],['max', 'max'],['mean', '均值'],['signed_p99_9', '有符号 P99.9']];
  return keys.filter(([k]) => numeric((r.metrics || {})[k])).map(([k, label]) =>({x: r.metrics[k], label}));
}
const plotPageSize = 64;
let plotPage = 0, summaryPage = 0;
function pageOf(items, page, key, unit) {
  const pages = Math.ceil(items.length / plotPageSize);
  $(key + 'Pager').hidden = pages <= 1;
  if (pages <= 1)return items;
  const start = page * plotPageSize;
  const end = Math.min(items.length, start + plotPageSize);
  $(key + 'PageInfo').textContent = `当前显示第 ${countFmt.format(start + 1)}–${countFmt.format(end)} 条${unit}，共 ${countFmt.format(items.length)} 条`;
  $(key + 'Prev').disabled = !page;
  $(key + 'Next').disabled = page + 1 >= pages;
  return items.slice(start, end);
}
$('plotPrev').onclick = () => { plotPage--; drawPlot(); };
$('plotNext').onclick = () => { plotPage++; drawPlot(); };
$('summaryPrev').onclick = () => { summaryPage--; renderSummary(); };
$('summaryNext').onclick = () => { summaryPage++; renderSummary(); };
async function drawPlot() {
  const version = ++renderVersion;
  const dist = state.mode === 'dist', key = dist ? state.chart: state.metric;
  currentTraces =[];
  lastPlot = null;
  $('plot').replaceChildren();
  $('plotNote').textContent = '';
  $('legend').replaceChildren();
  $('tooltip').hidden = true;
  setExport(false);
  const status = $('plotState');
  status.hidden = false;
  $('plotPager').hidden = true;
  if (!selected.length) {
    status.textContent = '勾选数据记录后即可比较。';
    return;
  }
  if (!key) {
    status.textContent = dist ? '所选记录没有分布图，可切换至「指标对比」。': '所选记录没有可绘制的数值指标。';
    return;
  }
  status.textContent = '正在读取所选记录的图表…';
  let failed = 0, messages =[], traces =[], missing = 0;
  const pooled = dist && pooledChartKeys.has(key) && $('poolRuns').checked;
  const groups = new Map();
  if (dist) {
    const available = selected.filter(r => chartKeys(r).includes(key));
    missing = selected.length - available.length;
    const candidates = pooled ? available : pageOf(available, plotPage, 'plot', '记录');
    const results = new Array(candidates.length);
    let i = 0, done = 0;
    async function worker() {
      while (i < candidates.length && version === renderVersion) {
        const idx = i++, r = candidates[idx];
        const cached = !!window.DSN_CHARTS[r.id];
        try {
          const charts = await loadCharts(r);
          if (version !== renderVersion) return;
          if (pooled) {
            addPooledHistogram(groups, key, r, charts[key]);
            continue;
          }
          const parts = key === 'pair_hist_overlay' ?[['histogram_ref_prob', 'BF16 参考'],['histogram_candidate_prob', r.run]]:[[key, '']];
          results[idx] = parts.map(([field, suffix]) => {
            const d = charts[field];
            if (!d || !Array.isArray(d.x) || !Array.isArray(d.y) || d.x.length !== d.y.length)throw new Error('图表坐标不完整');
            const points = d.x.map((x, j) =>({x, y: d.y[j], category: Array.isArray(d.labels) ? d.labels[j]: null, id: r.id}));
            return {
              id: r.id,
              label: labelOf(r) +(suffix ? ' · ' + suffix: ''),
              points,
              xlabel: d.xlabel || d.x_label || '',
              ylabel: d.ylabel || d.y_label || '',
              dots: points.length <= 30,
              labels: d.labels || null,
              annotations: key === 'signed_hist' && $('annotate').checked ? addAnnotations(r):[],
              description: d.note || d.description || d.binning || '',
              histKey: /_hist$|^histogram_.*_prob$/.test(field) ? field: null
            };
          });
        }
        catch (e) {
          failed++;
          if (messages.length < 2)messages.push(e.message);
        }
        finally {
          if (version === renderVersion && ++done % 128 === 0)
            status.textContent = `正在处理 ${countFmt.format(done)} / ${countFmt.format(candidates.length)} 条图表…`;
          // Large selections should not retain all loaded chart sidecars.
          if (r.chart_js && (pooled ? !cached : available.length > plotPageSize)) {
            delete window.DSN_CHARTS[r.id];
            loading.delete(r.id);
          }
        }
      }
    }
    await Promise.all(Array.from({length: Math.min(8, candidates.length)}, worker));
    if (version !== renderVersion)return;
    traces = pooled ? finishPooledHistograms(groups, key) : results.filter(Boolean).flat();
  } else {
    traces = trends(selected, key, $('axisDim').value);
    missing = selected.filter(r => !(key === 'per_step_relative_error_pct' && r.report_series && r.step == null)).length
      - traces.reduce((n, t) => n + (t.guide ? 0 : t.points.length), 0);
    traces = pageOf(traces, plotPage, 'plot', '曲线');
  }
  if (!traces.length) {
    status.textContent = failed ? `有 ${failed} 条图表读取失败。请保持 index.html 与配套图表目录同级。${messages[0]||''}`: '当前横轴或指标没有可显示的数值。';
    return;
  }
  const note =[];
  if (!$('plotPager').hidden)note.push('图中数据 CSV、SVG 和 PNG 导出当前显示的一组');
  if (pooled) {
    note.push('同方案、张量角色、计算方向、边界和分量内，按所选记录的元素数合并直方图');
    if (new Set(selected.filter(r => r.kind === 'raw' && r.consumer_role)
      .map(r => JSON.stringify([r.phase, r.consumer_role]))).size > 1) {
      note.push('当前包含多个消费布局，同一操作数出现在多个布局时会分别计数。可筛选阶段和消费算子角色查看单一布局');
    }
  }
  if (traces.some(t => t.guide))note.push('虚线表示完整训练过程的平均偏差与验收门槛');
  if (missing)note.push(`${missing} 条所选记录缺少该图形、指标或横轴值`);
  if (failed)note.push(`${failed} 条图表读取失败，请检查配套图表目录`);
  if (!dist && traces.some(t => t.onlyDots))note.push('同一系列在同一横坐标有多个值，仅显示散点');
  if (selected.some(r => r.kind === 'pair' || r.kind === 'temporal'))note.push('Δ = 方案值 − 同位置、同计算边界的 BF16 参考值');
  if (dist && traces[0].description)note.push(String(traces[0].description));
  if ($('logX').checked || $('logY').checked)note.push('对数轴仅显示正值');
  if (!pooled && $('annotate').checked && dist && key === 'signed_hist')note.push('虚线标示最小值、最大值、均值和有符号 P99.9，悬停可查看');
  $('plotNote').textContent = note.join('。');
  currentTraces = traces;
  const seen = new Map();
  for (const t of traces)seen.set(t.label,(seen.get(t.label) || 0) + 1);
  for (const t of traces)if (seen.get(t.label) > 1)t.label += ` · ${t.id}`;
  plotSvg(traces, {title: nameFor(key, dist ? chartNames: metricNames), logX: $('logX').checked, logY: $('logY').checked});
}

function setExport(on) {
  for (const key of['svgExport', 'pngExport', 'plotCsv'])$(key).disabled = !on;
}
const NS = 'http://www.w3.org/2000/svg';

function sv(tag, attrs = {}, s) {
  const e = document.createElementNS(NS, tag);
  for (const[k, v] of Object.entries(attrs)) {
    if (v == null)continue;
    if (k === 'xmlns')e.setAttributeNS('http://www.w3.org/2000/xmlns/', k, String(v)); else e.setAttribute(k, String(v));
  }
  if (s != null)e.textContent = s;
  return e;
}

function ticks(lo, hi, maxTicks, log) {
  if (log) {
    let a = Math.ceil(lo), b = Math.floor(hi), step = Math.max(1, Math.ceil((b - a + 1) / maxTicks));
    if (a <= b) {
      const arr =[];
      for (let v = a; v <= b; v += step)arr.push(v);
      return arr;
    }
  }
  const size =(hi - lo) / Math.max(2, maxTicks - 1), m = 10 ** Math.floor(Math.log10(size)), f = size / m;
  const s =(f <= 1 ? 1: f <= 2 ? 2: f <= 5 ? 5: 10) * m;
  const vals =[];
  for (let i = Math.ceil(lo / s); i <= Math.floor(hi / s) && vals.length < maxTicks + 2; i++)vals.push(i * s);
  return vals;
}

function plotSvg(traces, cfg) {
  const svg = $('plot'), wrap = $('plotWrap'), W = Math.max(320, Math.floor(wrap.clientWidth)), H = Math.max(190, Math.floor(wrap.clientHeight));
  const left = W < 540 ? 74: 84, right = 24, top = 24, bottom = 51, pw = W - left - right, ph = H - top - bottom;
  const domainX = v => cfg.logX ?(v > 0 ? Math.log10(v): NaN): v, domainY = v => cfg.logY ?(v > 0 ? Math.log10(v): NaN): v;
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const t of traces) {
    for (const p of t.points) {
      if (!numeric(p.x) || !numeric(p.y))continue;
      const x = domainX(p.x), y = domainY(p.y);
      if (!numeric(x) || !numeric(y))continue;
      xmin = Math.min(xmin, x);
      xmax = Math.max(xmax, x);
      ymin = Math.min(ymin, y);
      ymax = Math.max(ymax, y);
    }
  }
  for (const t of traces)for (const a of t.annotations ||[]) {
    const ax = domainX(a.x);
    if (numeric(ax)) {
      xmin = Math.min(xmin, ax);
      xmax = Math.max(xmax, ax);
    }
  }
  if (traces.some(t => t.histKey) && !cfg.logY && ymin > 0)ymin = 0;
  if (!isFinite(xmin)) {
    $('plotState').hidden = false;
    $('plotState').textContent = '当前轴设置下没有有限数据点。';
    return;
  }
  function range(a, b, isLog) {
    if (a === b) {
      const d = isLog ? .5: Math.max(Math.abs(a) * .05, a === 0 ? 1: Math.abs(a) * 1e-6);
      return[a - d, b + d];
    }
    return[a, b];
  }
  [xmin, xmax] = range(xmin, xmax, cfg.logX);
  [ymin, ymax] = range(ymin, ymax, cfg.logY);
  let pad =(ymax - ymin) * .04;
  if (isFinite(pad)) {
    ymax += pad;
    if (ymin !== 0 || cfg.logY)ymin -= pad;
  }
  const X = x => left +(domainX(x) - xmin) /(xmax - xmin) * pw, Y = y => top +(ymax - domainY(y)) /(ymax - ymin) * ph;
  svg.replaceChildren();
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('font-family', 'Arial, Microsoft YaHei, sans-serif');
  svg.setAttribute('font-size', '11');
  svg.setAttribute('fill', '#53665d');
  svg.append(sv('title', {}, cfg.title), sv('rect', {width: W, height: H, fill: 'white'}));
  const xt = traces[0], labelMap = new Map();
  if (Array.isArray(xt.labels))xt.points.forEach(p => labelMap.set(p.x, p.category));
  let xvals = ticks(xmin, xmax, Math.max(3, Math.min(9, Math.floor(pw / 85))), cfg.logX).map(t => cfg.logX ? 10 ** t: t);
  if (labelMap.size && labelMap.size <= 16 && !cfg.logX) {
    const stride = Math.max(1, Math.ceil(labelMap.size / Math.max(2, Math.floor(pw / 94))));
    xvals =[...labelMap.keys()].filter((x, i) => i % stride === 0 && x >= xmin && x <= xmax);
  }
  for (const x of xvals) {
    const pos = X(x);
    svg.append(sv('line', {x1: pos, x2: pos, y1: top, y2: H - bottom, stroke: '#edf1ed'}));
    let label = labelMap.get(x) || fmt(x);
    const e = sv('text', {x: pos, y: H - bottom + 17, 'text-anchor': 'middle'}, label.length > 16 ? label.slice(0, 15) + '…': label);
    e.append(sv('title', {}, label));
    svg.append(e);
  }
  for (const tick of ticks(ymin, ymax, 5, cfg.logY)) {
    const y = cfg.logY ? 10 ** tick: tick, pos = Y(y);
    svg.append(sv('line', {x1: left, x2: W - right, y1: pos, y2: pos, stroke: '#dfe7e0'}), sv('text', {x: left - 8, y: pos + 4, 'text-anchor': 'end'}, fmt(y)));
  }
  svg.append(sv('line', {x1: left, x2: W - right, y1: H - bottom, y2: H - bottom, stroke: '#a5b6ab'}), sv('text', {x: left, y: 14, 'font-size': 10}, xt.ylabel || ''), sv('text', {x: left + pw / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': 10}, xt.xlabel || ''));
  const defs = sv('defs'), clip = sv('clipPath', {id: 'dataClip'});
  clip.append(sv('rect', {x: left - 3, y: top - 3, width: pw + 6, height: ph + 6}));
  defs.append(clip);
  svg.append(defs);
  const layer = sv('g', {'clip-path': 'url(#dataClip)'});
  svg.append(layer);
  const hoverPoints =[];
  traces.forEach((t, i) => {
    const col = color(i);
    let path = '', move = true, dots =[];
    for (const p of t.points) {
      const xx = numeric(p.x) ? X(p.x): NaN, yy = numeric(p.y) ? Y(p.y): NaN;
      if (!numeric(xx) || !numeric(yy)) {
        move = true;
        continue;
      }
      path +=(move ? 'M': 'L') + xx.toFixed(2) + ' ' + yy.toFixed(2);
      move = false;
      const q = {x: xx, y: yy, p, t, col};
      dots.push(q);
      hoverPoints.push(q);
    }
    if (t.histKey) {
      let bars = '';
      const base = cfg.logY ? H - bottom: Y(0);
      for (const q of dots) {
        const unit = q.p.x, mag = Math.abs(unit);
        let lo, hi;
        if (t.histKey === 'signed_hist' && mag) {
          const half = 2 ** Math.floor(Math.log2(mag)) / 8;
          lo = unit - half;
          hi = unit + half;
        } else if (t.histKey.startsWith('error_') && mag) {
          lo = Math.min(unit, unit * 2);
          hi = Math.max(unit, unit * 2);
        } else {
          const step = {
            std_hist: .125,
            significand_hist: 1 / 16,
            block32_peak_energy_hist: 1 / 32,
            exponent_hist: 1,
            mx_element_code_hist: 1,
            mx_scale_code_hist: 1,
            mx_scale_exponent_hist: 1,
            histogram_ref_prob: 1,
            histogram_candidate_prob: 1
          }[t.histKey] || 0;
          lo = unit - step / 2;
          hi = unit + step / 2;
        }
        let a = Math.max(left, Math.min(W - right, X(lo))), b = Math.max(left, Math.min(W - right, X(hi)));
        if (!numeric(a))a = left;
        if (!numeric(b))b = W - right;
        if (b - a < 1.2) {
          a = q.x - .6;
          b = q.x + .6;
        }
        bars += `M${a.toFixed(2)} ${base.toFixed(2)}V${q.y.toFixed(2)}H${b.toFixed(2)}V${base.toFixed(2)}Z`;
      }
      layer.append(sv('path', {d: bars, fill: col, 'fill-opacity': traces.length === 1 ? .48: .16, stroke: col, 'stroke-width': .8}));
    }
    else if (!t.onlyDots)layer.append(sv('path', {d: path, fill: 'none', stroke: col, 'stroke-width': 1.8, 'stroke-dasharray': t.guide ? '6 3' : null, 'stroke-linejoin': 'round', opacity: .94}));
    if (!t.histKey &&(t.dots || dots.length === 1 || t.onlyDots)) {
      for (const q of dots)layer.append(sv('circle', {cx: q.x, cy: q.y, r: t.onlyDots ? 3: 2.8, fill: col, stroke: 'white', 'stroke-width': .6}));
    }
    for (const a of t.annotations ||[]) {
      const xx = X(a.x);
      if (!numeric(xx) || xx < left || xx > W - right)continue;
      const line = sv('line', {x1: xx, x2: xx, y1: top, y2: H - bottom, stroke: col, 'stroke-dasharray': '3 4', opacity: .68});
      line.append(sv('title', {}, `${t.label} · ${a.label} = ${fmt(a.x)}`));
      layer.append(line);
    }
  });
  const marker = sv('circle', {
    r: 4,
    fill: 'white',
    stroke: '#233f35',
    'stroke-width': 1.5,
    visibility: 'hidden',
    'pointer-events': 'none',
    'data-cursor': 'true'
  });
  svg.append(marker);
  const tip = $('tooltip');
  svg.onpointermove = ev => {
    const b = svg.getBoundingClientRect(), x =(ev.clientX - b.left) * W / b.width, y =(ev.clientY - b.top) * H / b.height;
    let nearest = null, best = 16 * 16;
    const slot = Math.floor((x - left) / 16);
    for (let j = slot - 1; j <= slot + 1; j++) {
      for (const q of(bands.get(j) ||[])) {
        const d =(q.x - x) ** 2 +(q.y - y) ** 2;
        if (d < best) {
          nearest = q;
          best = d;
        }
      }
    }
    if (!nearest) {
      marker.setAttribute('visibility', 'hidden');
      tip.hidden = true;
      return;
    }
    const q = nearest;
    marker.setAttribute('visibility', 'visible');
    marker.setAttribute('cx', q.x);
    marker.setAttribute('cy', q.y);
    marker.setAttribute('stroke', q.col);
    tip.textContent = `${q.t.label}\n${q.p.category||q.t.xlabel||'X'}  ${fmt(q.p.x)}\n${q.t.ylabel||'Y'}  ${fmt(q.p.y)}`;
    tip.hidden = false;
    tip.style.left = Math.max(2, Math.min(x + 12, W - tip.offsetWidth - 4)) + 'px';
    tip.style.top = Math.max(2, Math.min(y + 10, H - tip.offsetHeight - 4)) + 'px';
  };
  const bands = new Map();
  for (const q of hoverPoints) {
    const slot = Math.floor((q.x - left) / 16);
    if (!bands.has(slot))bands.set(slot,[]);
    bands.get(slot).push(q);
  }
  svg.onpointerleave =() => {
    marker.setAttribute('visibility', 'hidden');
    tip.hidden = true;
  };
  const legend = $('legend');
  legend.replaceChildren();
  traces.forEach((t, i) => {
    const item = asText('div', '', 'legItem');
    item.title = t.label;
    const sw = asText('span', '', 'swatch');
    sw.style.background = color(i);
    item.append(sw, asText('span', t.label, 'legText'));
    legend.append(item);
  });
  $('plotState').hidden = true;
  setExport(true);
  lastPlot = {width: W, height: H, title: cfg.title, traces};
}

function renderSummary() {
  const box = $('summaries'), area = $('summaryBody');
  box.hidden = !selected.length;
  if (!box.open) {
    area.replaceChildren();
    return;
  }
  const tab = document.createElement('table'), header = tab.createTHead().insertRow();
  const raw =['min', 'max', 'mean', 'abs_p99_9', 'quantile_method', 'quantile_n'], pair =['rel_l2', 'signed_mean', 'hist_kl'], temporal =['temporal_samples','temporal_sum_mean','temporal_sum_min','temporal_sum_max','temporal_sum_rms','temporal_sum_std'];
  const reported = ['per_step_relative_error_pct', 'mean_absolute_relative_loss_error_pct', 'threshold_pct'];
  const keys =[...raw, ...pair, ...temporal, ...reported].filter(k => selected.some(r => Object.hasOwn(r.metrics || {}, k)));
  for (const c of['记录', '来源 / 记录 ID', ...keys.map(k => nameFor(k, metricNames))])header.append(asText('th', c));
  const body = tab.createTBody();
  for (const r of pageOf(selected, summaryPage, 'summary', '记录')) {
    const tr = body.insertRow();
    tr.insertCell().textContent = labelOf(r);
    const c = tr.insertCell();
    c.className = 'chartSummarySource';
    const origin = [r.temporal_alignment,r.source, r.path, r.estimate_path, r.source_pointer, r.alignment, r.representation, r.acceptance_status, r.name, r.id].filter(present);
    c.textContent =[...new Set(origin)].join(' · ');
    for (const k of keys) {
      const cell = tr.insertCell(), v =(r.metrics || {})[k];
      cell.textContent = fmt(v);
      if (present(v))cell.title = String(v);
    }
  }
  area.replaceChildren(tab);
}
$('summaries').ontoggle = renderSummary;

function download(blob, name) {
  const a = document.createElement('a'), url = URL.createObjectURL(blob);
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

function asCSV(row) {
  return row.map(v => {
    if (v == null)return '';
    if (typeof v === 'object')v = JSON.stringify(v);
    return '"' + String(v).replaceAll('"', '""') + '"';
  }).join(',') + '\r\n';
}

function recordsCsv() {
  const fixed =['id', 'kind', 'run', 'step', 'rank', 'layer', 'component', 'role', 'phase', 'consumer_role', 'expert', 'microbatch', 'name', 'dtype', 'shape'];
  const extra = new Set();
  for (const r of filtered)for (const k of Object.keys(r))if (!fixed.includes(k) && !['metrics', 'charts', 'chart_js', 'chart_keys'].includes(k))extra.add(k);
  const columns = fixed.concat([...extra]);
  const mkeys = metricOrder.filter(k => filtered.some(r => Object.hasOwn(r.metrics || {}, k)));
  const parts =['\ufeff', asCSV(columns.concat(mkeys))];
  for (const r of filtered)parts.push(asCSV(columns.map(k => r[k]).concat(mkeys.map(k =>(r.metrics || {})[k]))));
  download(new Blob(parts, {type: 'text/csv;charset=utf-8'}), 'deepseek-filtered-records.csv');
}

function plotCsv() {
  const rows =['\ufeff', asCSV(['record_id', 'series', 'chart_or_metric', 'x', 'y', 'x_label', 'y_label', 'category', 'bin_count', 'pooled_tensors', 'pooled_finite_count', 'pooled_denominator'])];
  for (const t of currentTraces)for (const p of t.points)rows.push(asCSV([p.id, t.label, t.metricKey || (state.mode === 'dist' ? state.chart: state.metric), p.x, p.y, t.xlabel, t.ylabel, p.category, p.binCount, t.pooledTensors, t.pooledFinite, t.pooledDenominator]));
  download(new Blob(rows, {type: 'text/csv;charset=utf-8'}), 'deepseek-plot-data.csv');
}

function exportedSvg(plot) {
  const gap = 17, W = Math.max(plot.width, 570), list = plot.traces, H = plot.height + 54 + list.length * gap;
  const svg = sv('svg', {
    xmlns: NS,
    width: W,
    height: H,
    viewBox: `0 0 ${W} ${H}`,
    'font-family': 'Arial, Microsoft YaHei, sans-serif',
    'font-size': 11,
    fill: '#223c31'
  });
  svg.append(sv('rect', {width: W, height: H, fill: 'white'}), sv('text', {x: 22, y: 25, 'font-size': 17, 'font-weight': 600}, plot.title));
  const inner = $('plot').cloneNode(true);
  inner.querySelector('[data-cursor]')?.remove();
  inner.setAttribute('x', 0);
  inner.setAttribute('y', 31);
  inner.setAttribute('width', W);
  inner.setAttribute('height', plot.height);
  svg.append(inner);
  list.forEach((t, i) => {
    const y = plot.height + 46 + i * gap;
    svg.append(sv('line', {x1: 20, x2: 38, y1: y - 4, y2: y - 4, stroke: color(i), 'stroke-width': 3}), sv('text', {x: 46, y}, t.label));
  });
  return {xml: new XMLSerializer().serializeToString(svg), width: W, height: H};
}
async function exportPlot(kind) {
  if (!lastPlot)return;
  const data = exportedSvg(lastPlot), blob = new Blob([data.xml], {type: 'image/svg+xml;charset=utf-8'});
  if (kind === 'svg') {
    download(blob, 'deepseek-comparison.svg');
    return;
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const canvas = document.createElement('canvas'), scale = Math.min(2, 12000 / data.height, 12000 / data.width, Math.sqrt(32000000 /(data.width * data.height)));
    canvas.width = Math.max(1, Math.floor(data.width * scale));
    canvas.height = Math.max(1, Math.floor(data.height * scale));
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const png = await new Promise(res => canvas.toBlob(res, 'image/png'));
    if (!png)throw new Error();
    download(png, 'deepseek-comparison.png');
  } catch {
    $('plotNote').textContent = '此浏览器无法生成该尺寸的 PNG。SVG 可保留完整图表。';
  }finally {
    URL.revokeObjectURL(url);
  }
}

function setMode(mode) {
  state.mode = mode;
  plotPage = 0;
  setSelectors();
  drawPlot();
}
$('distribution').onclick =() => setMode('dist');
$('trend').onclick =() => setMode('trend');
$('seriesType').onchange = e => {
  plotPage = 0;
  state[state.mode === 'dist' ? 'chart': 'metric'] = e.target.value;
  updatePlotControls();
  drawPlot();
};
$('poolRuns').onchange = () => { plotPage = 0; updatePlotControls(); drawPlot(); };
$('axisDim').onchange = () => { plotPage = 0; drawPlot(); };
for (const k of['logX', 'logY', 'annotate'])$(k).onchange = drawPlot;
$('query').oninput =() => {
  state.query = $('query').value;
  refresh(true);
};
$('showTemporalDW').hidden = !rows.some(r => r.kind === 'temporal' && r.role === 'dW');
$('showTemporalDW').onclick = () => {
  const keep = new Set(['layer','rank','component','expert','microbatch','step','run']);
  for (const [key, values] of Object.entries(state.filters)) {
    if (!keep.has(key)) values.clear();
    if (key === 'role') values.add('dW');
    if (key === 'run') values.delete('bf16');
    filterDefs[key]();
  }
  state.auto = true;
  state.query = '';
  for (const id of ['query','filterMetric','lower','upper']) $(id).value = '';
  const tab = Array.from($('tabs').children).find(b => b.dataset.kind === 'temporal');
  tab.onclick();
};
$('reset').onclick =() => {
  state.kind = 'all';
  state.query = '';
  $('query').value = '';
  for (const id of ['filterMetric','lower','upper']) $(id).value = '';
  $('sortDir').value = 'none';
  for (const[key, values] of Object.entries(state.filters)) {
    values.clear();
    filterDefs[key]();
  }
  refresh(true);
};
$('pickPage').onclick =() => {
  manual();
  for (const r of filtered.slice(state.page * state.size,(state.page + 1) * state.size))state.selected.add(r.id);
  refresh();
};
$('pickAll').onclick =() => {
  manual();
  for (const r of filtered)state.selected.add(r.id);
  if (filtered.length > plotPageSize && state.mode === 'dist' && pooledChartKeys.has(state.chart))
    $('poolRuns').checked = true;
  refresh();
};
$('pickNone').onclick =() => {
  state.auto = false;
  state.selected.clear();
  refresh();
};
$('auto').onclick =() => {
  state.auto = true;
  refresh();
};
$('prev').onclick =() => {
  state.page--;
  drawTable();
};
$('next').onclick =() => {
  state.page++;
  drawTable();
};
$('pageSize').onchange = e => {
  state.size = Number(e.target.value);
  state.page = 0;
  drawTable();
};
$('exportCsv').onclick = recordsCsv;
$('plotCsv').onclick = plotCsv;
$('svgExport').onclick =() => exportPlot('svg');
$('pngExport').onclick =() => exportPlot('png');
let resizeTimer;
window.addEventListener('resize',() => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(drawPlot, 150);
});
if (rows.some(r => r.kind === 'raw')) state.kind = 'raw';
else if (rows.length && rows.every(r => r.kind === 'pair')) {
  state.kind = 'pair';
  state.chart = 'pair_hist_overlay';
  if (!rows.some(r => chartKeys(r).length))state.mode = 'trend';
}
else if (!rows.some(r => chartKeys(r).length)) {
  state.mode = 'trend';
  if (hasLossReport && rows.every(r => r.kind === 'observed')) {
    state.kind = 'observed';
    state.metric = 'per_step_relative_error_pct';
    $('axisDim').value = 'step';
  }
}
$('total').textContent = `${countFmt.format(rows.length)} 条记录`;
makeFilters();
makeMetricFilter();
getTabs();
buildColumns();
refresh();
