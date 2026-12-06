// Headless smoke test of the published Sales desk and of the standalone mitigation worksheet (fake DOM, no browser).
// Usage: jsc f02_sales_desk_final.js -- <snapshot root>
const ROOT = arguments[0];
const html = readFile(ROOT + '/reports/Spotter_AI_Pricing_Dashboard.html');
let n = 0; for (const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) { new Function(m[1]); n++; }
new Function(readFile(ROOT + '/reports/sales_price_chart.js'));
const mit = readFile(ROOT + '/reports/Sales_Mitigation_Dashboard.html');
let k = 0; for (const m of mit.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)) { if (m[1].trim()) { new Function(m[1]); k++; } }
print(`compiled: ${n} inline dashboard script(s), sales_price_chart.js, ${k} mitigation script(s); mitigation embeds sales_economics.js verbatim: ${mit.includes(readFile(ROOT + '/reports/sales_economics.js').trim())}`);
const els = new Map();
function el(id) {
  if (!els.has(id)) {
    const tag = html.match(new RegExp(`<[^>]*id="${id}"[^>]*>`));
    if (!tag) throw new Error('element id not in HTML: ' + id);
    const e = {id, _rows: [], textContent: '', dataset: {}, disabled: false, options: [], open: false, href: '', min: '', max: '',
      value: (tag[0].match(/ value="([^"]*)"/) || [, ''])[1], validity: {valid: true},
      get valueAsNumber() { return this.value === '' ? NaN : Number(this.value); },
      replaceChildren(...kids) { this._rows = []; this.options = kids; },
      insertRow() { const row = {cells: [], insertCell() { const c = {textContent: ''}; this.cells.push(c); return c; }}; this._rows.push(row); return row; },
      append(o) { this.options.push(o); }};
    if (id === 'sales-period') e.value = 'day';
    if (id === 'sales-zoom') e.value = (html.match(/id="sales-zoom"[\s\S]*?<option value="([^"]*)"/) || [, 'window'])[1];
    els.set(id, e);
  }
  return els.get(id);
}
globalThis.document = {getElementById: el};
globalThis.window = {addEventListener() {}};
globalThis.location = {hash: ''};
globalThis.Option = function (v) { this.value = v; };
globalThis.ResizeObserver = class { observe() {} };
if (typeof URLSearchParams === 'undefined') globalThis.URLSearchParams = class { constructor() { this.p = []; } set(a, b) { this.p.push(a + '=' + encodeURIComponent(b)); } toString() { return this.p.join('&'); } };
let chartCalls = 0; globalThis.renderSalesPriceChart = () => { chartCalls++; };       // chart drawing needs a real SVG DOM; compiled above only
load(ROOT + '/reports/sales_reference.js'); load(ROOT + '/reports/sales_economics.js'); load(ROOT + '/reports/sales_negotiation.js');
const by = id => el('sales-' + id);
print('route   : ' + by('route').textContent);
print('anchors : ' + by('forecast').textContent + ' | ' + by('base').textContent);
print('compare : ' + by('comparison').textContent);
print(`default ask field: "${by('ask').value}" (empty = Sales must choose); chart draws: ${chartCalls}`);
by('use-forecast').onclick();
print(`after "use forecast": ask=${by('ask').value}, markdown vs Advanced=${by('delta').textContent}; ${by('markdown-history').textContent}`);
by('ask').value = '900'; by('ask').oninput();
print(`ask 900: markdown vs Advanced=${by('delta').textContent}; ${by('markdown-history').textContent}`);
by('example').onclick();
print('offer   : ' + by('offer').textContent);
print('link    : ' + by('mitigation-link').href);
// a load through an unseen city: no lane P50, but an Advanced price must exist
const unseen = globalThis.salesReference.loads.find(r => r[7] === 'unseen_city');
by('date').value = unseen[5]; by('date').onchange(); by('load').value = unseen[0]; by('load').oninput();
print(`unseen-city load ${unseen[0]}: ${by('forecast').textContent} | ${by('base').textContent} | use-forecast disabled=${by('use-forecast').disabled}`);
