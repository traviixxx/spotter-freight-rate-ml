// Render the fixed-shipment model scenarios and the observations that define its P50.
globalThis.renderSalesPriceChart = function (svg, table, load, reference, data, fullYear) {
  const ns = 'http://www.w3.org/2000/svg';
  svg.replaceChildren();
  table.replaceChildren();
  if (!load?.curve?.length) return;

  const width = Math.max(275, svg.clientWidth), height = 235;
  const left = 55, right = width - 12, top = 25, bottom = height - 30;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const dates = data.dates;
  const utc = date => Date.parse(date + 'T00:00:00Z');
  const start = utc(fullYear ? data.start : dates[0]), end = utc(dates.at(-1));
  const x = date => left + (utc(date) - start) / (end - start) * (right - left);
  const q = data.q[load.tier];
  const values = load.curve.map(cents => cents / 100);
  const lower = values.map(v => v * Math.exp(-q)), upper = values.map(v => v * Math.exp(q));
  const serviceDay = dates.indexOf(load.date);
  lower[serviceDay] = load.lo;
  upper[serviceDay] = load.hi;
  const observations = fullYear ? reference?.observations ?? [] : [];
  const base = reference?.p50_usd;
  const limits = [...lower, ...upper, ...observations.map(row => row[1])];
  if (Number.isFinite(base)) limits.push(base);
  const low = Math.min(...limits), high = Math.max(...limits);
  const padding = Math.max((high - low) * 0.1, 1);
  const y = value => bottom - (value - low + padding) / (high - low + 2 * padding) * (bottom - top);
  const price = value => value.toLocaleString('vi-VN', {maximumFractionDigits: 2});
  function draw(tag, attributes, label) {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (label !== undefined) node.textContent = label;
    svg.append(node);
    return node;
  }
  function label(px, py, text, anchor = 'start') {
    draw('text', {x:px, y:py, 'text-anchor':anchor, fill:'#435c62', 'font-size':12}, text);
  }
  function row(date, kind, value) {
    const tr = table.insertRow();
    for (const content of [date, kind, value]) tr.insertCell().textContent = content;
  }
  const xy = (date, v) => x(date).toFixed(2) + ',' + y(v).toFixed(2);
  label(left, 14, 'USD/chuyến');
  for (let i = 0; i < 4; i++) {
    const value = low + (high - low) * i / 3;
    draw('line', {x1:left, x2:right, y1:y(value), y2:y(value), stroke:'#dce6e6'});
    label(left - 5, y(value) + 4, price(Math.round(value)), 'end');
  }
  const ticks = fullYear ? [data.start, '2025-05-01', dates[0], dates.at(-1)] :
    [dates[0], '2025-12-01', dates.at(-1)];
  ticks.forEach((d, i) => label(x(d), bottom + 22, d.slice(5).split('-').reverse().join('/'),
    i === 0 ? 'start' : i === ticks.length - 1 ? 'end' : 'middle'));

  const points = series => series.map((v, i) => xy(dates[i], v));
  draw('polygon', {points:[...points(lower), ...points(upper).reverse()].join(' '), fill:'#d6ede7'});
  if (Number.isFinite(base)) {
    draw('line', {x1:left, x2:right, y1:y(base), y2:y(base), stroke:'#805015', 'stroke-width':2, 'stroke-dasharray':'6 4'});
    row(data.start + ' – ' + data.end, 'P50 lịch sử', price(base));
  }
  for (const [day, value] of observations) {
    draw('circle', {cx:x(day), cy:y(value), r:3, fill:'#455970'});
    row(day, 'Giá đăng quan sát', price(value));
  }
  draw('polyline', {points:points(values).join(' '), fill:'none', stroke:'#086857', 'stroke-width':2.5});
  const sx = x(load.date), sy = y(load.forecast);
  draw('path', {d:`M ${sx} ${sy-6} l 6 6 -6 6 -6 -6 Z`, fill:'#102e34'});
  dates.forEach((date, i) => row(date, date === load.date ? 'Advanced · ngày vận chuyển' : 'Advanced',
    price(values[i]) + ' (' + price(lower[i]) + ' – ' + price(upper[i]) + ')'));
};
