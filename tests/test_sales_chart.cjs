// The Advanced curve changes only the date and keeps the shipment's own market index, so the 90%
// band is calibrated for the service date only. Run: node tests/test_sales_chart.cjs
const assert = require('node:assert/strict');
require('../reports/sales_price_chart.js');

const drawn = [];
globalThis.document = {createElementNS(_, tag) {
  const node = {tag, attributes: {}, textContent: '', setAttribute(key, value) { this.attributes[key] = String(value); }};
  drawn.push(node);
  return node;
}};
const svg = {clientWidth: 600, replaceChildren() {}, setAttribute() {}, append() {}};
const rows = [];
const table = {replaceChildren() {}, insertRow() {
  const row = [];
  rows.push(row);
  return {insertCell() { const cell = {textContent: ''}; row.push(cell); return cell; }};
}};
const data = {start: '2025-01-01', end: '2025-10-31', dates: ['2025-11-01', '2025-11-02', '2025-11-03', '2025-11-04']};
const load = {date: '2025-11-02', forecast: 1000, lo: 976, hi: 1025, tier: 'standard', curve: [99000, 100000, 103000, 97000]};

globalThis.renderSalesPriceChart(svg, table, load, {p50_usd: 950, observations: []}, data, false);

assert.equal(drawn.filter(node => node.tag === 'polygon').length, 0);
const bands = drawn.filter(node => node.attributes['data-band'] === 'service-date');
assert.equal(bands.length, 1);
const advanced = rows.filter(row => row[1].textContent.startsWith('Advanced'));
assert.equal(advanced.length, 4);
const withBand = advanced.filter(row => row[2].textContent.includes('–'));
assert.equal(withBand.length, 1);
assert.equal(withBand[0][0].textContent, '2025-11-02');
assert.ok(withBand[0][2].textContent.includes('976') && withBand[0][2].textContent.includes('1.025'));
