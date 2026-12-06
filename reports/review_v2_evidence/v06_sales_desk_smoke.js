// Headless smoke test of the Sales desk (reports/sales_negotiation.js) with a minimal fake DOM.
// Usage: jsc v06_sales_desk_smoke.js -- <repo root>
const ROOT = arguments[0];
const html = readFile(ROOT + '/reports/Spotter_AI_Pricing_Dashboard.html');
// 1. every inline script compiles
let n = 0; for (const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) { new Function(m[1]); n++; }
print(`inline scripts compiled: ${n}`);
// 2. fake DOM seeded from the HTML defaults
const els = new Map();
function el(id) {
  if (!els.has(id)) {
    const tag = html.match(new RegExp(`<[^>]*id="${id}"[^>]*>`));
    if (!tag) throw new Error('element id not in HTML: ' + id);
    const value = (tag[0].match(/ value="([^"]*)"/) || [, ''])[1];
    const e = {id, _rows: [], textContent: '', dataset: {}, disabled: false, options: [], open: false, value,
      get valueAsNumber() { return this.value === '' ? NaN : Number(this.value); }, validity: {valid: true},
      replaceChildren(...kids) { this._rows = []; this.options = kids; },
      insertRow() { const row = {cells: [], insertCell() { const c = {textContent: ''}; this.cells.push(c); return c; }}; this._rows.push(row); return row; },
      append(o) { this.options.push(o); }};
    if (id === 'sales-period') e.value = 'day';
    els.set(id, e);
  }
  return els.get(id);
}
globalThis.document = {getElementById: el};
globalThis.window = {addEventListener() {}};
globalThis.location = {hash: ''};
globalThis.Option = function (v) { this.value = v; };
load(ROOT + '/reports/sales_reference.js'); load(ROOT + '/reports/sales_economics.js'); load(ROOT + '/reports/sales_negotiation.js');
const by = id => el('sales-' + id);
const table = id => by(id)._rows.map(r => r.cells.map(c => c.textContent).join(' | '));
print('scope: ' + by('scope').textContent);
print('route: ' + by('route').textContent + ' · ' + by('base').textContent);
print('proof: ' + by('proof').textContent);
// 3. Sales flow: illustrative cargo profile, ask at P50, then ask 20% lower, then save
by('example').onclick();
print('--- ask = P50, example cost profile');
print(table('rows').join('\n')); print('offer: ' + by('offer').textContent);
by('ask').value = '757.01'; by('ask').oninput();
print('--- ask = 757.01 (P50 -20%)'); print(table('rows').slice(-1).join('\n')); print('offer: ' + by('offer').textContent + ' | shift=' + by('shift').value);
by('ask').value = by('ask').value; by('save').onclick();
print('saved: ' + by('saved').textContent + ' · ' + by('coverage').textContent); print(table('period-rows').join('\n'));
// 4. a validation load with no historical group
by('load').value = 'TE-000002'; by('load').oninput();
let noRef = null;
for (const [id, pickup, delivery, equipment] of globalThis.salesReference.loads) {
  if (!globalThis.salesReference.book[[pickup, delivery, equipment].join('|')] && id.slice(3) < '000200') { noRef = id; break; }
}
print('--- load without a historical group: ' + noRef);
by('date').value = globalThis.salesReference.loads.find(r => r[0] === noRef)[5]; by('date').onchange();
by('load').value = noRef; by('load').oninput();
print('proof: ' + by('proof').textContent + ' · ' + by('base').textContent + ' · rows=' + table('rows').length);
