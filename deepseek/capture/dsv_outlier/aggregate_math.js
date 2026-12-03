// Each input profile counts finite elements in their signed, native numeric units.
// Only the merged empirical support is sorted, never the underlying activations.
function poolDistribution(records) {
  const finite = Number.isFinite;
  const fields = ["n_total", "n_finite", "n_nan", "n_posinf", "n_neginf",
                  "n_zero", "n_positive", "n_negative"];
  const summary = {n_tensors: records.length};
  for (const field of fields) summary[field] = 0;
  const frequencies = new Map();
  const partials = [];
  let low = Infinity, high = -Infinity, approximate = false;
  let relativeBound = 0;

  function invalid(record, reason) {
    const name = record.meta && (record.meta.id || record.meta.name || record.meta.member);
    throw new Error((name ? name + "：" : "") + reason);
  }
  for (const record of records) {
    const s = record.summary;
    const p = record.profile;
    if (!s || !p || !["exact", "approx"].includes(p.mode) ||
        !Array.isArray(p.values) || !Array.isArray(p.counts)) {
      invalid(record, "缺少频数表。请用当前版本重新生成分析结果。");
    }
    if (p.values.length !== p.counts.length) invalid(record, "数值与频数列表的长度不同。");
    for (const field of fields) {
      if (!Number.isSafeInteger(s[field]) || s[field] < 0) invalid(record, "元素计数无效：" + field);
      summary[field] += s[field];
      if (!Number.isSafeInteger(summary[field])) invalid(record, "所选元素数超出浏览器的精确整数范围。");
    }
    if (s.n_finite + s.n_nan + s.n_posinf + s.n_neginf !== s.n_total)
      invalid(record, "有限值和非有限值的数量与总数不一致。");
    let prev = -Infinity, negative = 0, zero = 0, positive = 0;
    for (let i = 0; i < p.values.length; ++i) {
      const x = p.values[i], count = p.counts[i];
      if (!finite(x) || x <= prev || !Number.isSafeInteger(count) || count <= 0)
        invalid(record, "频数表中存在无效值、重复值或非正频数。");
      prev = x;
      if (x < 0) negative += count;
      else if (x > 0) positive += count;
      else zero += count;
      frequencies.set(x, (frequencies.get(x) || 0) + count);
    }
    if (negative !== s.n_negative || positive !== s.n_positive || zero !== s.n_zero ||
        negative + positive + zero !== s.n_finite)
      invalid(record, "频数表与原始统计的样本数或符号数不一致。");
    if (s.n_finite) {
      if (![s.min, s.max, s.mean, s.std, s.rms].every(finite) || s.std < 0 || s.rms < 0 ||
          p.values[0] !== s.min || p.values[p.values.length - 1] !== s.max)
        invalid(record, "频数表的范围或张量统计有误。");
      low = Math.min(low, s.min);
      high = Math.max(high, s.max);
      partials.push(s);
    }
    if (p.mode === "approx" && s.n_finite) {
      approximate = true;
      relativeBound = finite(p.max_relative_value_error) && relativeBound !== null
        ? Math.max(relativeBound, p.max_relative_value_error) : null;
    }
  }

  // A compensated sum limits cancellation when tensors have different signs/weights.
  function accumulator() {
    let total = 0, residue = 0;
    return {
      add(x) {
        const next = total + x;
        residue += Math.abs(total) >= Math.abs(x) ? (total - next) + x : (x - next) + total;
        total = next;
      },
      value() { return total + residue; }
    };
  }
  const values = Array.from(frequencies.keys()).sort((a, b) => a < b ? -1 : a > b ? 1 : 0);
  const counts = values.map(x => frequencies.get(x));
  const mode = approximate ? "approx" : "exact";
  const profile = {mode, values, counts, method: approximate ? "pooled_weighted_representatives" : "pooled_value_frequencies"};
  if (approximate && relativeBound !== null) profile.max_relative_value_error = relativeBound;
  const n = summary.n_finite;
  const scale = n ? Math.max(Math.abs(low), Math.abs(high)) : 0;
  const bounded = x => Math.max(-1, Math.min(1, x));
  const raw = x => scale * bounded(x);
  const scaled = x => scale ? x / scale : 0;
  const empiricalEnergy = accumulator();
  for (let i = 0; i < values.length; ++i) {
    const u = scaled(values[i]);
    empiricalEnergy.add(u * u * counts[i]);
  }
  const totalEnergy = empiricalEnergy.value();
  const ratio = (a, b) => b ? Math.max(0, Math.min(1, a / b)) : null;
  const share = x => ratio(x, totalEnergy);
  const signed = [["p001",1000,true],["p01",100,true],["p10",10,true],
                  ["p50",2,false],["p90",10,false],["p99",100,false],
                  ["p999",1000,false],["p9999",10000,false]];
  const absQuants = signed.map(([key,d,left]) => ["abs_" + key, d, left]);
  const tops = [["energy_top_1pct",100],["energy_top_0p1pct",1000],["energy_top_0p01pct",10000]];
  const cuts = [3,6,10];
  let average = null, sd = null, rms = null, rmsUnit = 0;
  if (n) {
    // Weight full-scan moments even when a tensor has a compressed frequency table.
    // Direct physical units preserve small residuals across cancellation of large means.
    const weightedMean = accumulator(), normalizedMean = accumulator();
    let squareScale = 0, squareSum = 0;
    function includeNorm(x) {
      const a = Math.abs(x);
      if (a > squareScale) {
        squareSum = squareSum * ((squareScale / a) ** 2) + 1;
        squareScale = a;
      } else if (a > 0) squareSum += (a / squareScale) ** 2;
    }
    const finishNorm = () => Math.min(scale, squareScale * Math.sqrt(squareSum));
    for (const s of partials) {
      const w = s.n_finite / n;
      weightedMean.add(w * s.mean);
      normalizedMean.add(w * scaled(s.mean));
      includeNorm(Math.sqrt(w) * s.rms);
    }
    average = weightedMean.value();
    average = Math.max(low, Math.min(high, finite(average) ? average : raw(normalizedMean.value())));
    rms = finishNorm();
    // Use exact frequency energy for the normalized threshold when available:
    // a subnormal RMS may already have rounded to zero in its physical units.
    rmsUnit = approximate ? scaled(rms) : Math.sqrt(totalEnergy / n);
    squareScale = 0; squareSum = 0;
    for (const s of partials) {
      const rootWeight = Math.sqrt(s.n_finite / n), delta = s.mean - average;
      includeNorm(rootWeight * s.std);
      includeNorm(finite(delta) ? rootWeight * delta : rootWeight * s.mean - rootWeight * average);
    }
    sd = finishNorm();
  }
  Object.assign(summary, {
    profile_mode: mode, min:n ? low : null, max:n ? high : null, absmax:n ? scale : null,
    mean:average, std:sd, rms:rms,
    absmax_over_rms:rmsUnit ? 1 / rmsUnit : null, zero_rate:ratio(summary.n_zero,n)
  });
  for (const [key] of [...signed, ...absQuants, ...tops]) summary[key] = null;
  // ceil((1-1/d) N) = N-floor(N/d), avoiding floating rank ambiguity at large N.
  const ceilDiv = d => n ? Math.floor((n - 1) / d) + 1 : 0;
  const signedRanks = signed.map(([key,d,left]) => [key,left ? ceilDiv(d) : n-Math.floor(n/d)]);
  let cumulative = 0, pending = 0;
  for (let i = 0; i < values.length; ++i) {
    cumulative += counts[i];
    while (pending < signedRanks.length && cumulative >= signedRanks[pending][1])
      summary[signedRanks[pending++][0]] = values[i];
  }

  let left = 0, right = values.length - 1, taken = 0;
  const topEnergy = tops.map(() => accumulator());
  const topRanks = tops.map(([,d]) => ceilDiv(d));
  const absRanks = absQuants.map(([,d,left]) => left ? n - ceilDiv(d) + 1 : Math.floor(n / d) + 1);
  const cutEnergy = cuts.map(() => accumulator()), cutHits = cuts.map(() => 0);
  let neg6 = 0, pos6 = 0;
  while (left <= right) {
    const i = Math.abs(values[left]) >= Math.abs(values[right]) ? left++ : right--;
    const value = values[i], k = counts[i], magnitude = Math.abs(value), unit = scaled(magnitude);
    const square = unit * unit;
    for (let a = 0; a < absRanks.length; ++a)
      if (absRanks[a] > taken && absRanks[a] <= taken + k) summary[absQuants[a][0]] = magnitude;
    for (let a = 0; a < topRanks.length; ++a) {
      const used = Math.min(k, topRanks[a]-taken);
      if (used > 0) topEnergy[a].add(square * used);
    }
    for (let a = 0; a < cuts.length; ++a) {
      if (unit > cuts[a] * rmsUnit) {
        cutHits[a] += k;
        cutEnergy[a].add(square * k);
        if (cuts[a] === 6) {
          if (value > 0) pos6 += k;
          else neg6 += k;
        }
      }
    }
    taken += k;
  }
  for (let a = 0; a < tops.length; ++a) summary[tops[a][0]] = share(topEnergy[a].value());
  for (let a = 0; a < cuts.length; ++a) {
    summary["hits_gt_"+cuts[a]+"rms"] = cutHits[a];
    summary["rate_gt_"+cuts[a]+"rms"] = ratio(cutHits[a], n);
    summary["energy_gt_"+cuts[a]+"rms"] = share(cutEnergy[a].value());
  }
  Object.assign(summary, {hits_gt_6rms:pos6+neg6, negative_hits_gt_6rms:neg6, positive_hits_gt_6rms:pos6});

  // Full/core share the pooled values. Each finite value contributes its actual
  // multiplicity to one interval, using [lo,hi) and a right-inclusive final bin.
  function histogram(lo, hi) {
    const edges = [], bins = [];
    let underflow = 0, overflow = 0;
    if (n) {
      edges.push(lo);
      if (lo !== hi) {
        for (let i = 1; i < 100; ++i) {
          const t = i * .01;
          const edge = lo < 0 && hi > 0 ? lo * (1 - t) + hi * t : lo + (hi - lo) * t;
          if (edge > edges[edges.length-1] && edge < hi) edges.push(edge);
        }
      }
      edges.push(hi);
      bins.push(...new Array(edges.length-1).fill(0));
      let j = 0;
      for (let i = 0; i < values.length; ++i) {
        const x = values[i], k = counts[i];
        if (x < lo) underflow += k;
        else if (x > hi) overflow += k;
        else {
          while (j < bins.length-1 && x >= edges[j+1]) ++j;
          bins[j] += k;
        }
      }
    }
    return {edges, counts:bins, underflow, overflow};
  }
  const coreExtent = raw(Math.min(1, 3 * rmsUnit));
  const full = histogram(low, high), coreLo = Math.max(low,-coreExtent), coreHi = Math.min(high,coreExtent);
  const core = (coreLo === low && coreHi === high) ? full : histogram(coreLo,coreHi);
  return {format:"dsv-distribution-v1", profile, summary, histograms:{full,core}};
}

if (typeof module !== "undefined" && module.exports) module.exports = {poolDistribution};
