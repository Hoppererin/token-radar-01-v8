// Token Radar v8 — the dashboard. Reads window.RADAR (../data.js), renders the
// board, the detail view, the validation panel, the integrity strip and the
// live-token table. No fetch, no network, no external assets.
(function () {
  var R = window.RADAR;
  if (!R) { document.body.innerHTML = '<p style="padding:20px">Token Radar: no data (data.js did not load).</p>'; return; }

  function money(n) {
    if (n === null || n === undefined) return '—';
    var abs = Math.abs(n);
    if (abs >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (abs >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (abs >= 1e3) return '$' + (n / 1e3).toFixed(1) + 'K';
    return '$' + Math.round(n);
  }
  // change_7d arrives as a PERCENTAGE (e.g. -2.19 means -2.19%), so it is shown as-is, not multiplied by 100.
  function pct(x) {
    if (x === null || x === undefined) return '—';
    var s = x.toFixed(1) + '%';
    return (x > 0 ? '+' : '') + s;
  }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function ratio(r) { return r.toFixed(2) + 'x'; }

  // ---- header ----
  document.getElementById('meta').textContent =
    'Model radar-v8: ' + R.blend_grouped.toFixed(1) + ' grouped median-residual / ' + (1 - R.blend_grouped).toFixed(1) +
    ' ridge-LAD (lambda ' + R.ridge_lambda + ') · curve ln(mcap) = ' + R.curve_a.toFixed(4) + ' + ' + R.curve_s.toFixed(4) +
    ' ln(TVL) · snapshot ' + R.as_of + ' · ' + R.board_size + ' pre-token rows (' + R.watchlist_size + ' watchlist + ' +
    R.early_size + ' early) · ' + R.live_size + ' live tokens set aside';
  document.getElementById('uncertainty').innerHTML =
    '<b>Read the range, not the point.</b> Implied value is a centre, not a promise. The typical held-out error is ' +
    R.validation.error_median_log + ' in log terms (about ' + R.validation.error_factor_typical + 'x on value), and the 90th-percentile error is ' +
    R.validation.error_p90_log + ' (about ' + R.validation.error_factor + 'x). A real launch since the snapshot (infinifi, a Yield protocol) priced about 10x below its model centre, ' +
    'because a fresh launch can price at a small fraction of the typical market-cap/TVL ratio. The board shows implied / ' +
    R.validation.error_factor_typical + ' to implied x ' + R.validation.error_factor_typical + ' — and even that band is a guide, not a guarantee.';
  document.getElementById('foot').textContent =
    'Token Radar v8 · source ' + R.source + ' · snapshot ' + R.as_of + ' · fitted at runtime from ' + R.integrity.comps +
    ' token-bearing protocols · no data is fetched at runtime';

  // ---- filters ----
  var q = document.getElementById('q'), verdictSel = document.getElementById('verdict'),
      catSel = document.getElementById('category'), chainSel = document.getElementById('chain'),
      topnSel = document.getElementById('topn');
  var cats = {}, chains = {};
  R.rows.forEach(function (r) { if (r.category) cats[r.category] = 1; r.chains.forEach(function (c) { chains[c] = 1; }); });
  Object.keys(cats).sort().forEach(function (c) { var o = document.createElement('option'); o.textContent = c; catSel.appendChild(o); });
  Object.keys(chains).sort().forEach(function (c) { var o = document.createElement('option'); o.textContent = c; chainSel.appendChild(o); });

  var selected = null;
  function filtered() {
    var needle = (q.value || '').trim().toLowerCase();
    return R.rows.filter(function (r) {
      if (verdictSel.value && r.verdict !== verdictSel.value) return false;
      if (catSel.value && r.category !== catSel.value) return false;
      if (chainSel.value && r.chains.indexOf(chainSel.value) < 0) return false;
      if (needle && (r.name + ' ' + r.slug).toLowerCase().indexOf(needle) < 0) return false;
      return true;
    });
  }
  function renderBoard() {
    var list = filtered();
    var n = parseInt(topnSel.value, 10);
    var shown = list.slice(0, n);
    var tb = document.getElementById('rows');
    tb.innerHTML = shown.map(function (r) {
      var chg = r.change_7d === null ? '<span class="conf">—</span>' :
        '<span class="' + (r.change_7d >= 0 ? 'up' : 'down') + '">' + pct(r.change_7d) + '</span>';
      return '<tr data-slug="' + esc(r.slug) + '"' + (selected === r.slug ? ' class="sel"' : '') + '>' +
        '<td class="num">' + r.rank + '</td>' +
        '<td><span class="name">' + esc(r.name) + '</span><br><span class="slug">' + esc(r.slug) + '</span></td>' +
        '<td>' + esc(r.category || '—') + '</td>' +
        '<td class="chains">' + esc(r.chains.slice(0, 3).join(', ')) + (r.chains.length > 3 ? ' +' + (r.chains.length - 3) : '') + '</td>' +
        '<td class="num">' + money(r.tvl_usd) + '</td>' +
        '<td class="num">' + chg + '</td>' +
        '<td class="num"><b>' + money(r.implied_value_usd) + '</b><br><span class="conf">' + money(r.implied_low_usd) + ' – ' + money(r.implied_high_usd) + '</span></td>' +
        '<td class="num">' + Math.round(r.peer_percentile * 100) + '<span class="conf">th</span><br><span class="conf">' + esc(r.peer_group) + '</span></td>' +
        '<td><span class="pill ' + r.verdict + '">' + r.verdict + '</span><br><span class="conf">' + esc(r.confidence) + '</span></td>' +
        '</tr>';
    }).join('');
    document.getElementById('count').textContent = shown.length + ' of ' + list.length + ' rows';
    Array.prototype.forEach.call(tb.querySelectorAll('tr'), function (tr) {
      tr.addEventListener('click', function () { showDetail(tr.getAttribute('data-slug')); });
    });
  }

  // ---- detail ----
  function showDetail(slug) {
    var r = null;
    for (var i = 0; i < R.rows.length; i++) if (R.rows[i].slug === slug) { r = R.rows[i]; break; }
    if (!r) return;
    selected = slug;
    renderBoard();
    var d = document.getElementById('detail');
    d.hidden = false;
    document.getElementById('d-name').textContent = r.rank + '. ' + r.name + ' — ' + r.verdict + ' (' + r.confidence + ' confidence)';
    document.getElementById('d-meta').textContent =
      r.slug + ' · ' + (r.category || 'uncategorised') + ' · ' + r.chains.join(', ') +
      ' · TVL ' + money(r.tvl_usd) + ' · 7d ' + pct(r.change_7d) +
      (r.age_days === null ? ' · age unknown (listed_at missing)' : ' · listed ' + r.age_days + ' days ago');
    document.getElementById('d-implied').textContent = money(r.implied_value_usd);
    document.getElementById('d-range').textContent =
      'Plausible range ' + money(r.implied_low_usd) + ' – ' + money(r.implied_high_usd) +
      ' (implied / ' + R.validation.error_factor_typical + ' to implied x ' + R.validation.error_factor_typical + ', the typical held-out error).';
    document.getElementById('d-model').textContent =
      'Model: grouped ln(mcap) ' + r.model_grouped_log.toFixed(2) + ' · ridge ln(mcap) ' + r.model_ridge_log.toFixed(2) +
      ' · blended ' + r.model_blended_log.toFixed(2) + ' · group offset ' + (r.model_group_offset >= 0 ? '+' : '') + r.model_group_offset.toFixed(2) + '.';
    document.getElementById('d-peer').textContent = Math.round(r.peer_percentile * 100) + 'th percentile';
    document.getElementById('d-peer-text').textContent =
      'Against ' + r.peer_n + ' token-bearing ' + r.peer_group + ' peers, this protocol\'s implied market-cap/TVL ratio sits at the ' +
      Math.round(r.peer_percentile * 100) + 'th percentile.';
    document.getElementById('d-peer-spread').textContent =
      'Peer median ratio ' + ratio(r.peer_median_ratio) + ' · IQR ' + ratio(r.peer_q1_ratio) + ' – ' + ratio(r.peer_q3_ratio) +
      ' · a ratio above the peer median is what makes a FARM verdict, not the raw implied value alone.';
    document.getElementById('d-verdict').textContent = r.verdict + ' — ' + r.confidence;
    document.getElementById('d-cost').textContent =
      'Costed: ' + money(r.capital_usd) + ' capital + ' + money(r.gas_usd) + ' gas, held about ' + r.hold_days +
      ' days. A FARM verdict only pays if the token launches near the centre of its range; at the low end of the range the same trade loses money.';
    document.getElementById('d-conf').textContent =
      'Confidence is ' + r.confidence.toLowerCase() + ' because the data score and the peer count behind it are what they are — a thin peer set or a missing listed_at caps it.';
    document.getElementById('d-steps').innerHTML = r.farm_steps.map(function (s) { return '<li>' + esc(s) + '</li>'; }).join('');
    d.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  document.getElementById('detail-close').addEventListener('click', function () {
    document.getElementById('detail').hidden = true; selected = null; renderBoard();
  });
  [q, verdictSel, catSel, chainSel, topnSel].forEach(function (el) { el.addEventListener('input', renderBoard); el.addEventListener('change', renderBoard); });

  // ---- validation ----
  var v = R.validation;
  function vCard(e) {
    return '<div class="v-card"><h3>' + esc(e.name) + '</h3><div class="val">' + e.value.toFixed(3) + '</div>' +
      '<div class="ci">95% interval ' + e.lo.toFixed(3) + ' – ' + e.hi.toFixed(3) + ' · ' + esc(e.n) + '</div>' +
      '<p>' + esc(e.reading) + '</p><p class="fine">' + esc(e.kind) + '</p></div>';
  }
  document.getElementById('v-cards').innerHTML = vCard(v.cv) + vCard(v.walk_forward) + vCard(v.blind30);
  document.getElementById('v-tail').textContent =
    'Across the 30 blind holdouts, ' + Math.round(v.within_30pct * 100) + '% of held-out launches land within 30% of the prediction. ' +
    'The typical error is ' + v.error_median_log + ' in log terms (about ' + v.error_factor_typical + 'x on value); the 90th-percentile error is ' +
    v.error_p90_log + ' (about ' + v.error_factor + 'x). The frozen seed-999 blind split scores ' + v.blind_999.med_abs_log +
    ' with a median percentage error of ' + Math.round(v.blind_999.median_pct_err * 100) + '%.';

  // ---- integrity ----
  var ig = R.integrity;
  var stats = [
    ['Protocols', ig.protocols], ['Token-bearing (comps)', ig.comps], ['Pre-token', ig.pre_token],
    ['Watchlist', ig.watchlist], ['Board rows', ig.board_rows],
    ['Missing listed_at', ig.missing_listed_at + ' (' + ig.missing_listed_at_pct + '%)'],
    ['Missing change_7d', ig.missing_change_7d], ['Unknown category', ig.unknown_category],
  ];
  document.getElementById('i-stats').innerHTML = stats.map(function (s) {
    return '<span class="stat"><b>' + esc(String(s[1])) + '</b>' + esc(s[0]) + '</span>';
  }).join('');
  document.getElementById('i-handling').innerHTML =
    ig.handling.map(function (h) { return '<li>' + esc(h) + '</li>'; }).join('') +
    '<li>' + esc(ig.uncertainty_note) + '</li>';

  // ---- live tokens ----
  document.getElementById('live-rows').innerHTML = R.live.map(function (p) {
    return '<tr><td><span class="name">' + esc(p.name) + '</span><br><span class="slug">' + esc(p.slug) + '</span></td>' +
      '<td>' + esc(p.category || '—') + '</td>' +
      '<td class="chains">' + esc(p.chains.slice(0, 3).join(', ')) + '</td>' +
      '<td class="num">' + money(p.tvl_usd) + '</td>' +
      '<td class="num">' + money(p.mcap_usd) + '</td>' +
      '<td class="num">' + pct(p.change_7d) + '</td></tr>';
  }).join('');

  renderBoard();
})();
