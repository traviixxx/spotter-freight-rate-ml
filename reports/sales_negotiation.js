// Keep the original CommonJS entry point for offline callers.
if (typeof module !== 'undefined') module.exports = require('./sales_economics.js');
if (typeof document !== 'undefined') {
  const {markdown, periodBounds, quoteScenarios, summarizePeriod} = globalThis.salesEconomics;
  const by = id => document.getElementById('sales-' + id);
  const currency = new Intl.NumberFormat('vi-VN', {style: 'currency', currency: 'USD'});
  const usd = cents => cents == null ? '—' : currency.format(cents / 100);
  const fmtMargin = percent => percent == null ? '—' : percent.toFixed(2) + '%';
  const fields = ['fixed', 'rate', 'cap', 'margin', 'deduction'];
  const readProfile = () => Object.fromEntries(fields.map(field => [field, by(field).value]));
  const profiles = new Map();
  const saved = new Map();
  const data = globalThis.salesReference;
  // Decode the compact offline export at the boundary.
  const loads = (data?.loads ?? []).map(([id, pickup, delivery, equipment, weight, date, forecast, tier, lo, hi, curve]) =>
    ({id, pickup, delivery, equipment, weight, date, forecast, tier, lo, hi, curve}));
  let choices = new Map(), load, reference, lines = [];
  const profileKey = () => JSON.stringify([load?.id, by('cargo').value.trim()]);

  function input(id, scale, min, max) {
    const el = by(id), v = el.valueAsNumber;
    return el.validity.valid && Number.isFinite(v) && v >= min && v <= max ? Math.round(scale*v) : NaN;
  }
  function rowOf(table, values) {
    const row = table.insertRow();
    for (const value of values) row.insertCell().textContent=value;
  }
  function renderPeriod() {
    const entries = [...saved].filter(([id]) => choices.has(id)).map(([, entry]) => entry);
    by('coverage').textContent = entries.length + ' / ' + choices.size +
      ' chuyến trong kỳ đã có kịch bản. Biên kỳ = tổng lãi / tổng NET (Advanced & Ask phủ đủ mọi chuyến đã ghi; P49–P51 chỉ tính trên chuyến có lịch sử tuyến).';
    const body = by('period-rows');
    body.replaceChildren();
    for (const {name, count, net, averageNet, profit, marginPct} of summarizePeriod(entries)) {
      rowOf(body, [name, count, usd(net), usd(averageNet), usd(profit), fmtMargin(marginPct)]);
    }
  }

  function readTerms() {
    return {
      cargo: by('cargo').value.trim(),
      fixed: input('fixed', 100, 0, 1e7),
      rate: input('rate', 100, 0, 1e5),
      deduction: input('deduction', 100, 0, 1e7),
      capacity: input('cap', 1, 1, 1e6),
      requested: input('loadweight', 1, 1, 1e6),
      margin: input('margin', 100, 0, 99.99),
    };
  }

  function render() {
    const ask = input('ask', 100, 0, 1e7);
    const delta = markdown(ask, load?.forecast);
    by('delta').textContent = fmtMargin(delta);
    by('markdown-history').textContent = 'Markdown so với P50 lịch sử · ' +
      fmtMargin(markdown(ask, reference?.p50_usd)) +
      '. Markdown dương khi ask thấp hơn mốc, âm khi ask cao hơn mốc.';
    by('desk').dataset.direction = delta > 0 ? 'down' : delta < 0 ? 'up' : 'flat';
    by('saved').textContent = '';

    const params = new URLSearchParams();
    if (load) {
      params.set('load', load.id);
      for (const field of ['ask', ...fields, 'loadweight']) {
        if (by(field).value && by(field).validity.valid) {
          params.set(field === 'loadweight' ? 'weight' : field, by(field).value);
        }
      }
    }
    by('mitigation-link').href = 'Sales_Mitigation_Dashboard.html#' + params;
    const terms = readTerms();
    const body = by('rows');
    body.replaceChildren();
    by('caption').textContent = 'NET và lãi giả định nếu bán ở từng mức giá' +
      (terms.cargo ? ' · ' + terms.cargo : '');
    lines = load ? quoteScenarios(reference, ask, terms, load.forecast) : [];
    for (const line of lines) {
      rowOf(body, [line.name, usd(line.price), usd(line.net), usd(line.profit),
        fmtMargin(line.marginPct), line.maxLoad?.toLocaleString('vi-VN') ?? '—']);
    }
    const offer = lines.find(line => line.name === 'Ask');
    const complete = Number.isFinite(offer?.profit);
    by('save').disabled = !complete || terms.requested > terms.capacity;
    by('offer').textContent = complete ? offerText(offer, terms) :
      'Chọn chuyến, nhập ask, khoản khấu trừ, loại hàng, tải và chi phí để tính NET và lãi.';
  }

  function offerText(offer, {requested, capacity}) {
    const terms = [];
    if (offer.profit < 0) {
      terms.push(`ASK LỖ ${usd(-offer.profit)} tại tải yêu cầu. Ask hòa vốn ${usd(offer.breakEven)}.`);
    } else if (offer.profit === 0) {
      terms.push('Ask hòa vốn. Lãi bằng 0.');
    } else {
      terms.push(`Lãi ${usd(offer.profit)} tại tải yêu cầu, biên ${fmtMargin(offer.marginPct)}.`);
    }
    if (requested > capacity) {
      terms.push(`Quá tải ${requested - capacity} lb. Giảm tải hoặc chia chuyến rồi tính lại chi phí cố định.`);
    }
    if (offer.cost > offer.budget) {
      const condition = requested > capacity ? 'Nếu có xe đủ tải' : 'Giữ tải';
      terms.push(`${condition}: phản giá ít nhất ${usd(offer.floor)} (tăng ${usd(offer.floor - offer.price)}) để có lãi và đạt biên.`);
      terms.push(offer.budget >= 0
        ? `Giữ ask và tải: cần giảm tổng chi phí ít nhất ${usd(offer.cost - offer.budget)}.`
        : 'NET không đủ dương. Cần nâng ask hoặc giảm khấu trừ trước khi thương lượng chi phí.');
    }
    terms.push(offer.maxLoad
      ? `Giữ ask này: tối đa ${offer.maxLoad} lb có lãi và đạt biên.`
      : 'Giữ ask này: chưa bán được 1 lb có lãi và đạt biên.');
    return terms.join(' ');
  }

  function selectCargo() {
    const profile = profiles.get(profileKey()) ?? {};
    for (const field of fields) by(field).value = profile[field] ?? '';
    render();
  }

  function syncShift() {
    const delta = markdown(input('ask', 100, 0, 1e7), load?.forecast) ?? 0;
    by('shift').min = Math.min(-50, Math.floor(delta));
    by('shift').value = delta;
  }

  function drawChart() {
    globalThis.renderSalesPriceChart(by('chart'), by('chart-rows'), load, reference, data, by('zoom').value === 'all');
  }

  function selectLoad() {
    load = choices.get(by('load').value.trim());
    reference = load && data.book[[load.pickup, load.delivery, load.equipment].join('|')];
    by('route').textContent = load
      ? `${load.pickup} → ${load.delivery} · ${load.equipment} · ${load.date}`
      : 'Chọn mã chuyến có trong kỳ.';
    by('base').textContent = 'P50 lịch sử · ' + usd(reference ? Math.round(reference.p50_usd * 100) : null);
    const hasForecast = Number.isFinite(load?.forecast) && load.forecast > 0;
    by('forecast').textContent = 'Giá Advanced của chuyến · ' + usd(hasForecast ? Math.round(load.forecast * 100) : null);
    const difference = reference && hasForecast ? 100 * (load.forecast / reference.p50_usd - 1) : null;
    by('comparison').textContent = hasForecast ? 'Ngày ' + load.date + ' · Advanced so với P50: ' +
      fmtMargin(difference) + ' · Khoảng dự báo mục tiêu 90%: ' + usd(Math.round(load.lo * 100)) +
      ' – ' + usd(Math.round(load.hi * 100)) + '.' : '';
    by('use-forecast').disabled = !hasForecast;
    by('proof').textContent = reference
      ? `n = ${reference.reference_n} · Dòng trung vị: ${reference.median_ids} · P49–P51: ${usd(Math.round(reference.p49_usd * 100))} – ${usd(Math.round(reference.p51_usd * 100))}`
      : 'Chưa có nhóm lịch sử tương ứng. Có thể nhập ask và chi phí đã biết để tính riêng.';

    const entry = saved.get(load?.id);
    by('ask').value = entry?.ask ?? '';
    by('loadweight').value = entry?.weight ?? (load?.weight > 0 ? Math.round(load.weight) : '');
    by('cargo').value = entry?.cargo ?? '';
    by('shift').disabled = !hasForecast;
    syncShift();
    drawChart();
    if (entry) profiles.set(profileKey(), entry.profile);
    selectCargo();
  }

  function selectPeriod() {
    const [start, end] = periodBounds(by('date').value, by('period').value);
    choices = new Map(loads.filter(row => row.date >= start && row.date <= end).map(row => [row.id, row]));
    by('scope').textContent = `${start} → ${end} · ${choices.size} chuyến · kịch bản theo ngày vận chuyển.`;
    by('loads').replaceChildren(...Array.from(choices.keys(), id => new Option(id)));
    if (!choices.has(by('load').value)) by('load').value = choices.keys().next().value ?? '';
    selectLoad();
    renderPeriod();
  }

  by('save').onclick = () => {
    if (!load || by('save').disabled) return;
    saved.set(load.id, {lines, ask: by('ask').value, cargo: by('cargo').value.trim(),
      weight: by('loadweight').value, profile: readProfile()});
    renderPeriod();
    by('saved').textContent = 'Đã ghi ' + load.id + ' vào kỳ.';
  };
  by('period').onchange = selectPeriod;
  by('zoom').onchange = drawChart;
  new ResizeObserver(drawChart).observe(by('chart'));
  by('date').onchange = selectPeriod;
  by('load').oninput = selectLoad;
  by('use-forecast').onclick = () => {
    by('ask').value = load.forecast.toFixed(2);
    syncShift();
    render();
  };
  by('cargo').oninput = selectCargo;
  for (const field of fields) {
    by(field).oninput = () => {
      const name = by('cargo').value.trim();
      if (name) {
        profiles.set(profileKey(), readProfile());
        if (!Array.from(by('kinds').options).some(option => option.value === name)) {
          by('kinds').append(new Option(name));
        }
      }
      render();
    };
  }
  by('example').onclick = () => {
    by('cargo').value = 'Hàng khô · minh họa';
    profiles.set(profileKey(), {fixed: 400, rate: 15, cap: 42000, margin: 10, deduction: 0});
    selectCargo();
  };
  by('shift').oninput = () => {
    if (load?.forecast > 0) by('ask').value = (load.forecast * (1 - Number(by('shift').value) / 100)).toFixed(2);
    render();
  };
  by('ask').oninput = () => {
    syncShift();
    render();
  };
  by('loadweight').oninput = render;
  function openReplay() {
    if (['#quote', '#monitor', '#pipeline', '#trace'].includes(location.hash)) {
      document.getElementById('historic-replay').open = true;
    }
  }
  window.addEventListener('hashchange', openReplay);
  openReplay();
  selectPeriod();
}
