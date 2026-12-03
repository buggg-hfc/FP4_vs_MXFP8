async function loadScopeIndex() {
  const manifest = JSON.parse(document.getElementById('reportData').textContent);
  const parts = manifest.parts;
  const warnings = Object.values(manifest.issues || {}).reduce((sum, n) => sum + n, 0);
  document.getElementById('coverageState').textContent =
    [manifest.status === 'partial' ? '部分数据未完成' : null,
     warnings ? '覆盖说明及问题 '+warnings+' 条' : null].filter(Boolean).join('，');
  const fields = [
    ['layer', document.getElementById('scopeLayer')],
    ['rank', document.getElementById('scopeRank')],
    ['component', document.getElementById('scopeComponent')]
  ];
  const range = document.getElementById('sourceRange');
  const message = document.getElementById('rangeCount');
  const anchor = parts.find(p => p.count > 0) || {};
  const hash = new URLSearchParams(location.hash.slice(1));
  const total = parts.reduce((sum, p) => sum + p.count, 0);
  for (const [k, el] of fields) {
    const values = [...new Set(parts.map(p => String(p[k])))];
    values.sort((a, b) => a.localeCompare(b, 'zh-CN', {numeric:true}));
    const specified = hash.getAll(k);
    for (const value of values) {
      const checked = specified.length ? specified.includes(value)
        : total <= 24000 || k === 'component' || value === String(anchor[k]);
      el.add(new Option(value, value, checked, checked));
    }
    el.size = Math.max(2, Math.min(5, values.length));
  }
  const choices = () => {
    const selected = fields.map(([k, el]) => [k, new Set([...el.selectedOptions].map(o => o.value))]);
    return parts.filter(p => selected.every(([k, values]) => values.has(String(p[k]))));
  };
  const count = list => list.reduce((n,p) => n+p.count, 0);
  function update() {
    const n = count(choices());
    message.textContent = '选中 ' + n.toLocaleString() + ' 条记录';
  }
  for (const [, el] of fields) el.onchange = update;
  document.getElementById('scopeAll').onclick = () => {
    for (const [, el] of fields) for (const opt of el.options) opt.selected = true;
    update();
  };
  document.getElementById('scopeForm').onsubmit = event => {
    event.preventDefault();
    if (!choices().length) { message.textContent = '请选择至少一个有数据的范围'; return; }
    const params = new URLSearchParams();
    for (const [k, el] of fields) for (const opt of el.selectedOptions) params.append(k, opt.value);
    const url = new URL(location.href);
    url.hash = params.toString();
    if (url.hash !== location.hash) {
      window.addEventListener('hashchange', () => location.reload(), {once:true});
      location.replace(url.href);
    } else {
      location.reload();
    }
  };
  const chosen = choices();
  document.getElementById('rangeSummary').textContent =
    count(chosen).toLocaleString() + ' / ' + total.toLocaleString() + ' 条记录';
  range.open = count(chosen) < total;
  range.hidden = parts.length <= 1;
  update();

  const rows = [];
  function unpack(keys, values) {
    const obj = Object.create(null);
    for (let i = 0; i < keys.length; i++) obj[keys[i]] = values[i];
    return obj;
  }
  window.DSPQ_CHUNK = data => {
    for (const [meta,values,fields,numbers,charts] of data.rows) {
      const r = unpack(data.keys[meta], values);
      r.metrics = unpack(data.keys[fields], numbers);
      r.chart_keys = data.charts[charts];
      rows.push(r);
    }
  };
  const loadOne = part => new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = part.file;
    const previous = rows.length;
    script.onerror = () => { script.remove(); reject(new Error('无法读取 '+part.file+'，请复制完整 report 目录')); };
    script.onload = () => {
      script.remove();
      if (rows.length - previous !== part.count) reject(new Error('索引记录数不符 '+part.file));
      else resolve();
    };
    document.head.append(script);
  });
  try {
    for (const part of chosen) {
      document.getElementById('scope').textContent =
        '正在载入 ' + rows.length.toLocaleString() + ' / ' + count(chosen).toLocaleString() + ' 条记录…';
      await loadOne(part);
    }
  } finally {
    delete window.DSPQ_CHUNK;
  }
  return rows;
}
