// Run the repo's CommonJS test and extra property checks under JavaScriptCore (no Node on this machine).
// Usage: jsc v05_js_tests.js -- <repo root>
const ROOT = arguments[0];
const assert = {
  equal(a, b) { if (a !== b) throw new Error(`equal failed: ${a} !== ${b}`); },
  ok(v) { if (!v) throw new Error('ok failed'); },
  deepEqual(a, b) { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`deepEqual failed: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`); },
};
const dirname = p => p.slice(0, p.lastIndexOf('/'));
function normalize(p) { const out = []; for (const s of p.split('/')) { if (s === '..') out.pop(); else if (s !== '.') out.push(s); } return out.join('/'); }
function makeRequire(base) {
  return name => {
    if (name === 'node:assert/strict') return assert;
    const path = normalize(base + '/' + name);
    const module = {exports: {}};
    (new Function('module', 'exports', 'require', readFile(path)))(module, module.exports, makeRequire(dirname(path)));
    return module.exports;
  };
}
const req = makeRequire(ROOT + '/tests');
(new Function('require', readFile(ROOT + '/tests/test_sales_net.cjs')))(req);
print('tests/test_sales_net.cjs: all assertions passed');

// Property checks on loadEconomics (cents, cents per 1,000 lb, basis points)
const {loadEconomics} = req('../reports/sales_economics.js');
let seed = 12345; const rnd = n => (seed = (seed * 1103515245 + 12345) % 2147483648, seed % n);
let checked = 0, bad = [];
for (let i = 0; i < 200000; i++) {
  const fixed = rnd(200000), rate = rnd(5000), capacity = 1 + rnd(48000), requested = 1 + rnd(capacity);
  const margin = rnd(6000), deduction = rnd(20000), ask = 1 + rnd(1500000);
  const e = loadEconomics(ask, fixed, rate, capacity, requested, margin, deduction);
  const meets = (a, w) => { const net = a - deduction, cost = fixed + Math.ceil(rate * w / 1000);
    return net - cost >= 1 && (net - cost) * 10000 >= margin * net; };            // profit >= 1 cent and margin >= target
  // 1. floor is the smallest ask that meets the target at the requested load
  if (!meets(e.floor, requested) || meets(e.floor - 1, requested)) bad.push(['floor', ask, fixed, rate, capacity, requested, margin, deduction, e.floor]);
  // 2. maxLoad is the largest load (<= capacity) that meets the target at this ask
  if (e.maxLoad > 0 && !meets(ask, e.maxLoad)) bad.push(['maxLoad not feasible', ask, fixed, rate, capacity, requested, margin, deduction, e.maxLoad]);
  if (e.maxLoad < capacity && meets(ask, e.maxLoad + 1)) bad.push(['maxLoad not maximal', ask, fixed, rate, capacity, requested, margin, deduction, e.maxLoad]);
  // 3. break-even ask gives zero profit
  if (loadEconomics(e.breakEven, fixed, rate, capacity, requested, margin, deduction).profit !== 0) bad.push(['breakEven', ask]);
  checked++;
}
print(`property checks: ${checked} random cases, violations: ${bad.length}`);
for (const b of bad.slice(0, 8)) print('  ' + JSON.stringify(b));
