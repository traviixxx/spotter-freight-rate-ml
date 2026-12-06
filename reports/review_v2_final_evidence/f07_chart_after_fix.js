// Render the fixed Advanced chart with the real Sales reference data and a fake SVG (no browser).
// Usage: jsc f07_chart_after_fix.js -- <repo root>
const ROOT = arguments[0];
load(ROOT + '/reports/sales_reference.js');
load(ROOT + '/reports/sales_price_chart.js');
const data = globalThis.salesReference;
print('sales_reference.js keys: ' + Object.keys(data).join(', '));
let drawn, rows;
globalThis.document = {createElementNS(_, tag) { const n = {tag, a: {}, setAttribute(k, v) { this.a[k] = String(v); }}; drawn.push(n); return n; }};
const svg = {clientWidth: 640, replaceChildren() {}, setAttribute() {}, append() {}};
const table = {replaceChildren() {}, insertRow() { const r = []; rows.push(r); return {insertCell() { const c = {textContent: ''}; r.push(c); return c; }}; }};
const pick = [data.loads[0], data.loads.find(r => r[7] === 'unseen_city'), data.loads.find(r => r[7] === 'missing_feature')];
for (const [id, pickup, delivery, equipment, weight, date, forecast, tier, lo, hi, curve] of pick) {
  for (const fullYear of [false, true]) {
    drawn = []; rows = [];
    const reference = data.book[[pickup, delivery, equipment].join('|')];
    globalThis.renderSalesPriceChart(svg, table, {id, date, forecast, tier, lo, hi, curve}, reference, data, fullYear);
    const adv = rows.filter(r => r[1].textContent.startsWith('Advanced'));
    const banded = adv.filter(r => r[2].textContent.includes('–'));
    const bad = drawn.filter(n => Object.values(n.a).some(v => /NaN|undefined|Infinity/.test(v)));
    print(`${id} (${tier}, ${date}, ${fullYear ? 'full year' : 'Nov-Dec'}): polygons ${drawn.filter(n => n.tag === 'polygon').length}, service-date bands ${drawn.filter(n => n.a['data-band']).length}, Advanced rows ${adv.length}, rows with a band ${banded.length} -> ${banded.map(r => r[0].textContent + ' ' + r[2].textContent).join('; ')}; attributes with NaN/undefined: ${bad.length}`);
  }
}
