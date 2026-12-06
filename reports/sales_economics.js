// Prices in cents per trip, variable cost in cents per 1,000 lb, margin in basis points.
(function () {
  const referenceLevels = ['P49', 'P50', 'P51'];
  const allLevels = [...referenceLevels, 'Advanced', 'Ask'];

  function markdown(askCents, anchorUsd) {
    if (!Number.isFinite(askCents) || !(anchorUsd > 0)) return null;
    return 100 * (1 - askCents / Math.round(anchorUsd * 100));
  }

  function loadEconomics(ask, fixed, rate, capacity, requested, margin, deduction = 0) {
    const net = ask - deduction;
    const cost = fixed + Math.ceil(rate * requested / 1000);
    const profit = net - cost;
    // Even at a zero target margin, a profitable load must earn at least one cent.
    const budget = Math.min(net - 1, Math.floor(net * (10000 - margin) / 10000));
    let maxLoad = capacity;
    if (budget < fixed) maxLoad = 0;
    else if (rate > 0) maxLoad = Math.min(capacity, Math.floor((budget - fixed) * 1000 / rate));

    return {
      net, budget, cost, maxLoad, profit,
      marginPct: net > 0 ? 100 * profit / net : null,
      breakEven: cost + deduction,
      floor: deduction + Math.max(cost + 1, Math.ceil(cost * 10000 / (10000 - margin))),
    };
  }

  function quoteScenarios(reference, ask, terms, forecast) {
    const prices = referenceLevels.flatMap(name => {
      const price = reference?.[name.toLowerCase() + '_usd'];
      return Number.isFinite(price) ? [[name, Math.round(100 * price)]] : [];
    });
    if (Number.isFinite(forecast) && forecast > 0) prices.push(['Advanced', Math.round(100 * forecast)]);
    if (Number.isFinite(ask)) prices.push(['Ask', ask]);

    const {fixed, rate, capacity, requested, margin, deduction} = terms;
    const complete = terms.cargo && [fixed, rate, capacity, requested, margin, deduction].every(Number.isFinite);
    return prices.map(([name, price]) => {
      const economics = complete ? loadEconomics(price, fixed, rate, capacity, requested, margin, deduction) : {};
      return {name, price, net: Number.isFinite(deduction) ? price - deduction : null, ...economics};
    });
  }

  function periodBounds(date, period) {
    const day = new Date(date + 'T00:00:00Z');
    if (!Number.isFinite(day.getTime())) return ['', ''];
    if (period === 'week') day.setUTCDate(day.getUTCDate() - (day.getUTCDay() + 6) % 7);
    const start = day.toISOString().slice(0, 10);
    if (period === 'week') day.setUTCDate(day.getUTCDate() + 6);
    return [start, day.toISOString().slice(0, 10)];
  }

  function summarizePeriod(entries) {
    const totals = new Map();
    for (const {lines} of entries) {
      for (const {name, net, profit} of lines) {
        const total = totals.get(name) ?? {name, count: 0, net: 0, profit: 0};
        total.count++;
        total.net += net;
        total.profit += profit;
        totals.set(name, total);
      }
    }
    return allLevels.filter(name => totals.has(name)).map(name => {
      const total = totals.get(name);
      return {...total, averageNet: total.net / total.count,
        marginPct: total.net > 0 ? 100 * total.profit / total.net : null};
    });
  }

  const api = {markdown, loadEconomics, quoteScenarios, periodBounds, summarizePeriod};
  if (typeof module !== 'undefined') module.exports = api;
  else globalThis.salesEconomics = api;
})();
