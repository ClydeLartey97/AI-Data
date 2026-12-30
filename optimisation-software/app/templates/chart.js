
(function () {
  // Native half-hourly series. It arrives as a start time and a list of
  // values (null for a missing half-hour), or as separate time and value
  // lists, and is turned back into points here.
  var P = (function (c) {
    var out = [];
    for (var i = 0; i < c.v.length; i++)
      if (c.v[i] !== null) out.push({ t: c.t ? c.t[i] : c.t0 + i * c.step, v: c.v[i] });
    return out;
  })(__POINTS__);
  var CFG = __CFG__;
  // Shared with the page, which builds its data table from the same points.
  (window.CHART_DATA = window.CHART_DATA || {})[CFG.key] = P;

  var root = document.getElementById(CFG.id);
  var svg = root.querySelector(".ch-main");
  var sub = root.querySelector(".ch-sub");
  var nav = root.querySelector(".ch-nav");
  var q = function (s) { return root.querySelector(s); };
  var W = 1000, H = CFG.height, PAD_T = 8, PAD_B = 30, PAD_L = 60;
  var SUB_H = __HSUB__, NAV_H = __HNAV__;
  var HALF = 1800000, HOUR = 3600000, DAY = 86400000;

  var LAST = P.length ? P[P.length - 1].t : 0;
  var FIRST = P.length ? P[0].t : 0;

  // Holes in the raw data. A time axis has to show them: an index axis joins
  // the readings either side and the reader never learns months are missing.
  var GAPS = [];
  for (var gi = 1; gi < P.length; gi++)
    if (P[gi].t - P[gi - 1].t > 3 * HALF) GAPS.push({ a: P[gi - 1].t + HALF, b: P[gi].t });
  var ALL_SORTED = P.map(function (p) { return p.v; }).sort(function (a, b) { return a - b; });

  // Zoom is a TIME WINDOW, not an index pair, so it survives changes to the
  // candle interval. Switching from 1h to 6h candles keeps you looking at the
  // same stretch of time, which is what every trading platform does.
  var S = { range: CFG.start, interval: 0, type: "area", win: null, utc: true,
            ma: false, ema: false, pct: false, boll: false, spread: false, prev: false,
            grid: true, cross: true, yZoom: 1, yOffset: 0, logY: false, pctChange: false,
            days: "all", hFrom: 0, hTo: 24, measure: false };
  var view = null, histView = null, heatView = null, measured = null;

  // SVG elements do not reliably reflect the `.hidden` IDL property back to
  // the content attribute (unlike HTMLElement), so every toggle goes through
  // the real attribute instead.
  function setHidden(el, flag) { if (!el) return; if (flag) el.setAttribute("hidden", ""); else el.removeAttribute("hidden"); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  var fmt = new Intl.NumberFormat("en-GB", {
    minimumFractionDigits: CFG.precision, maximumFractionDigits: CFG.precision });
  var pctFmt = new Intl.NumberFormat("en-GB", {
    minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "always" });
  function plain(v) {
    // -0.00 is not a price. Rounding can land a value just below zero and
    // the formatter faithfully prints the sign.
    if (Object.is(v, -0) || (v < 0 && v > -Math.pow(10, -CFG.precision) / 2)) v = 0;
    return (v < 0 ? "-" : "") + CFG.prefix + fmt.format(Math.abs(v));
  }
  function num(v) {
    if (S.pctChange && !isDistribution(S.type)) return pctFmt.format(v) + "%";
    return plain(v);
  }
  function withUnit(text) { return CFG.prefix ? text : text + " " + CFG.unit; }
  function signed(v) { return (v > 0 ? "+" : v < 0 ? "-" : "") + CFG.prefix + fmt.format(Math.abs(v)); }

  // ---- time zone helpers ---------------------------------------------------
  function zp(ms) {
    var d = new Date(ms);
    return S.utc
      ? { y: d.getUTCFullYear(), mo: d.getUTCMonth(), d: d.getUTCDate(), wd: d.getUTCDay(), h: d.getUTCHours(), mi: d.getUTCMinutes() }
      : { y: d.getFullYear(), mo: d.getMonth(), d: d.getDate(), wd: d.getDay(), h: d.getHours(), mi: d.getMinutes() };
  }
  function zms(y, mo, d, h) { return S.utc ? Date.UTC(y, mo, d, h || 0) : new Date(y, mo, d, h || 0).getTime(); }
  var dtfCache = {};
  function dtf(key, o) {
    var k = key + (S.utc ? "u" : "l");
    if (!dtfCache[k]) { if (S.utc) o.timeZone = "UTC"; dtfCache[k] = new Intl.DateTimeFormat("en-GB", o); }
    return dtfCache[k];
  }
  function when(ms, fine) {
    return fine
      ? dtf("fine", { weekday: "short", day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date(ms))
      : dtf("date", { weekday: "short", day: "numeric", month: "short", year: "numeric" }).format(new Date(ms));
  }
  function isoDay(ms) { var z = zp(ms); return z.y + "-" + ("0" + (z.mo + 1)).slice(-2) + "-" + ("0" + z.d).slice(-2); }
  function duration(ms) {
    var h = Math.round(ms / HOUR);
    if (h < 48) return h + " h";
    var d = Math.round(ms / DAY);
    return d < 120 ? d + " days" : (ms / (365.25 * DAY)).toFixed(1) + " years";
  }

  // ---- filters ---------------------------------------------------------------
  function filterOn() { return S.days !== "all" || !(S.hFrom === 0 && S.hTo === 24); }
  function keep(t) {
    if (!filterOn()) return true;
    var z = zp(t);
    if (S.days === "weekdays" && (z.wd === 0 || z.wd === 6)) return false;
    if (S.days === "weekends" && z.wd !== 0 && z.wd !== 6) return false;
    if (S.hFrom === S.hTo || (S.hFrom === 0 && S.hTo === 24)) return true;
    return S.hFrom < S.hTo ? (z.h >= S.hFrom && z.h < S.hTo) : (z.h >= S.hFrom || z.h < S.hTo);
  }
  function filterText() {
    var parts = [];
    if (S.days !== "all") parts.push(S.days === "weekdays" ? "weekdays" : "weekends");
    if (!(S.hFrom === 0 && S.hTo === 24) && S.hFrom !== S.hTo)
      parts.push(("0" + S.hFrom).slice(-2) + ":00–" + ("0" + S.hTo).slice(-2) + ":00");
    return parts.join(", ");
  }
  function rawIn(win) {
    var out = [];
    for (var i = 0; i < P.length; i++) { var p = P[i]; if (p.t >= win[0] && p.t <= win[1] && keep(p.t)) out.push(p); }
    return out;
  }

  // ---- windows ---------------------------------------------------------------
  function rangeWin(key) {
    var span = CFG.ranges[key];
    if (span === null || span === undefined) return [FIRST, LAST];
    if (span === "ytd") return [Math.max(FIRST, zms(zp(LAST).y, 0, 1)), LAST];
    return [Math.max(FIRST, LAST - span), LAST];
  }
  function windowMs() { return S.win || rangeWin(S.range); }
  function clampWin(a, b) {
    var span = Math.min(b - a, LAST - FIRST);
    if (a < FIRST) { a = FIRST; b = a + span; }
    if (b > LAST) { b = LAST; a = b - span; }
    return [Math.max(FIRST, a), Math.min(LAST, b)];
  }
  function setWin(a, b) { S.win = clampWin(a, b); measured = null; draw(); }

  // Auto interval targets ~200 candles across the visible window, snapped to
  // intervals a person reads naturally.
  var STEPS = [HALF, HOUR, 2 * HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 7 * DAY, 30 * DAY];
  function interval(win) {
    if (S.interval) return S.interval * 1000;
    var ideal = (win[1] - win[0]) / 200;
    for (var i = 0; i < STEPS.length; i++) if (STEPS[i] >= ideal) return STEPS[i];
    return STEPS[STEPS.length - 1];
  }

  function bucket(win, iv) {
    var out = [], cur = null;
    for (var i = 0; i < P.length; i++) {
      var p = P[i];
      if (p.t < win[0] || p.t > win[1] || !keep(p.t)) continue;
      var slot = Math.floor(p.t / iv) * iv;
      if (!cur || cur.t !== slot) {
        cur = { t: slot, o: p.v, h: p.v, l: p.v, c: p.v, m: p.v, n: 1, _s: p.v, ta: p.t, tz: p.t };
        out.push(cur);
      } else {
        cur.h = Math.max(cur.h, p.v); cur.l = Math.min(cur.l, p.v);
        cur.c = p.v; cur.n++; cur._s += p.v; cur.m = cur._s / cur.n; cur.tz = p.t;
      }
    }
    return out;
  }

  // Rebasing to percent change is a unit transform, applied after bucketing
  // so OHLC relationships within a candle still hold in the new unit.
  function rebase(pts, base) {
    if (!S.pctChange || !pts.length || !base) return pts;
    return pts.map(function (p) {
      return { t: p.t, n: p.n, ta: p.ta, tz: p.tz,
        o: (p.o / base - 1) * 100, h: (p.h / base - 1) * 100,
        l: (p.l / base - 1) * 100, c: (p.c / base - 1) * 100, m: (p.m / base - 1) * 100 };
    });
  }

  function sma(v, n) { var o = [], s = 0; for (var i = 0; i < v.length; i++) {
    s += v[i]; if (i >= n) s -= v[i - n]; o.push(i >= n - 1 ? s / n : null); } return o; }
  function ema(v, n) { var o = [], k = 2 / (n + 1), pr = null;
    for (var i = 0; i < v.length; i++) { pr = pr === null ? v[i] : v[i] * k + pr * (1 - k); o.push(pr); }
    return o; }
  function stddev(v, n) { var o = [];
    for (var i = 0; i < v.length; i++) {
      if (i < n - 1) { o.push(null); continue; }
      var s = 0; for (var j = i - n + 1; j <= i; j++) s += v[j];
      var mean = s / n, sq = 0;
      for (var k2 = i - n + 1; k2 <= i; k2++) sq += (v[k2] - mean) * (v[k2] - mean);
      o.push(Math.sqrt(sq / n));
    }
    return o; }
  function quantile(s, p) { if (!s.length) return 0;
    var i = (s.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i);
    return s[lo] + (s[hi] - s[lo]) * (i - lo); }
  function rank(sorted, v) { var lo = 0, hi = sorted.length;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (sorted[mid] < v) lo = mid + 1; else hi = mid; } return lo; }

  function niceStep(range, want) {
    var raw = range / Math.max(want, 1); if (raw <= 0) return 1;
    var mag = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / mag;
    return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * mag;
  }

  // Ticks on real calendar boundaries (midnight, Mondays, month starts), not
  // evenly spaced indexes, so a label always names a moment a reader knows.
  var FIXED = [HALF, HOUR, 2 * HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 7 * DAY, 14 * DAY];
  function timeTicks(w0, w1, max) {
    var span = w1 - w0, out = [], step = 0, months = 0;
    for (var i = 0; i < FIXED.length; i++) if (span / FIXED[i] <= max) { step = FIXED[i]; break; }
    if (step) {
      var off = S.utc ? 0 : -new Date(w0).getTimezoneOffset() * 60000;
      var align = step >= 7 * DAY ? 4 * DAY : 0;      // 5 Jan 1970 was a Monday
      for (var t = Math.ceil((w0 + off - align) / step) * step + align - off; t <= w1; t += step) out.push(t);
    } else {
      var opts = [1, 2, 3, 6, 12, 24, 60];
      for (var j = 0; j < opts.length; j++) { months = opts[j]; if (span / (months * 30.44 * DAY) <= max) break; }
      var z = zp(w0), idx = z.y * 12 + z.mo;
      if (zms(z.y, z.mo, 1) < w0) idx++;
      idx = Math.ceil(idx / months) * months;
      for (var t2 = zms(Math.floor(idx / 12), idx % 12, 1); t2 <= w1; idx += months, t2 = zms(Math.floor(idx / 12), idx % 12, 1)) out.push(t2);
    }
    return out.map(function (tt) {
      var zz = zp(tt), label, major = false;
      if (step && step < DAY) {
        if (zz.h === 0 && zz.mi === 0) { label = dtf("wdd", { weekday: "short", day: "numeric" }).format(new Date(tt)); major = true; }
        else label = ("0" + zz.h).slice(-2) + ":" + ("0" + zz.mi).slice(-2);
      } else if (step) {
        label = dtf("dmo", { day: "numeric", month: "short" }).format(new Date(tt));
        major = zz.d === 1;
      } else {
        major = zz.mo === 0;
        label = major ? String(zz.y) : dtf("mon", { month: "short" }).format(new Date(tt));
      }
      return { t: tt, label: label, major: major };
    });
  }

  function isDistribution(t) { return t === "histogram" || t === "heatmap"; }

  // Controls that only mean something for a continuous time series are
  // dimmed rather than hidden when a distribution view is active, so the
  // toolbar layout never jumps as the type changes.
  function setAvailability() {
    var distribution = isDistribution(S.type);
    root.querySelectorAll(".ch-intervals button, .ch-overlays button").forEach(function (b) { b.disabled = distribution; });
    root.querySelectorAll('[data-act="y-in"],[data-act="y-out"],[data-act="log"],[data-act="pctchg"],[data-act="measure"]')
      .forEach(function (b) { b.disabled = distribution; });
    setHidden(q("[data-legend]"), S.type !== "heatmap");
    root.querySelectorAll(".ch-ranges button").forEach(function (b) {
      b.classList.toggle("on", !S.win && b.dataset.r === S.range);
    });
  }

  // One drawing unit is one pixel, so text is the same size on every screen.
  var drawnAt = 0;
  function fit() {
    var full = root.classList.contains("ch-full"), wide = Math.round(svg.getBoundingClientRect().width);
    if (!wide) return;
    W = Math.max(260, wide); PAD_L = W < 600 ? 46 : 60;
    svg.style.height = full ? "" : CFG.height + "px";
    H = full ? Math.max(260, Math.round(svg.getBoundingClientRect().height)) : CFG.height;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    sub.setAttribute("viewBox", "0 0 " + W + " " + SUB_H); sub.style.height = SUB_H + "px";
    nav.setAttribute("viewBox", "0 0 " + W + " " + NAV_H); nav.style.height = NAV_H + "px";
    if (drawnAt !== W) { navPts = null; drawnAt = W; }
  }
  var redraw;
  window.addEventListener("resize", function () { clearTimeout(redraw); redraw = setTimeout(draw, 60); });

  // Cheap is the lowest third of the readings shown and expensive the highest
  // third, as on Overview. The line changes colour where it crosses them.
  function colourByPrice(raw, refVal, Y) {
    var key = q("[data-key]"), grad = q(".ch-prices");
    if (!CFG.priced || !grad) return false;
    var v = raw.map(function (p) { return p.m; }).sort(function (a, b) { return a - b; });
    var low = v[Math.floor((v.length - 1) / 3)], high = v[Math.ceil((v.length - 1) * 2 / 3)], on = high - low > 0.005;
    setHidden(key, !on);
    if (!on) return false;
    function place(value) {
      var shown = S.pctChange && refVal ? (value / refVal - 1) * 100 : value;
      return Math.max(0, Math.min(1, (Y(shown) - PAD_T) / (H - PAD_T - PAD_B)));
    }
    grad.setAttribute("y1", PAD_T); grad.setAttribute("y2", H - PAD_B);
    var a = place(high), b = place(low);
    if (S.pctChange && refVal < 0) { grad.innerHTML = ""; return false; }
    grad.innerHTML = [["dear", 0], ["dear", a], ["mid", a], ["mid", b], ["cheap", b], ["cheap", 1]].map(function (stop) {
      return '<stop class="ch-stop-' + stop[0] + '" offset="' + stop[1].toFixed(4) + '"/>'; }).join("");
    q("[data-key-low]").textContent = "Cheap, up to " + plain(low);
    q("[data-key-high]").textContent = "Expensive, from " + plain(high);
    return true;
  }

  function draw() {
    fit();
    setAvailability();
    var win = windowMs();
    setHidden(q('[data-act="reset"]'), !(S.win || S.yZoom !== 1 || S.yOffset));
    syncTimeControls(win);
    drawNav(win);
    keyStats(win);
    perfStrip();
    if (S.type === "histogram") { view = null; heatView = null; drawHistogram(); return; }
    if (S.type === "heatmap") { view = null; histView = null; drawHeatmap(); return; }
    histView = null; heatView = null;
    drawSeries(win);
  }

  function syncTimeControls(win) {
    var from = q("[data-from]"), to = q("[data-to]");
    from.min = to.min = isoDay(FIRST); from.max = to.max = isoDay(LAST);
    if (document.activeElement !== from) from.value = isoDay(win[0]);
    if (document.activeElement !== to) to.value = isoDay(win[1]);
    var f = filterText();
var day = function (ms) { return dtf("short", { day: "numeric", month: "short", year: "numeric" }).format(new Date(ms)); };
    q("[data-winlabel]").textContent = day(win[0]) + " – " + day(win[1]) +
      (S.win ? ", " + duration(win[1] - win[0]) : "") + (f ? ", " + f : "");
    q('[data-act="prev"]').disabled = win[0] <= FIRST;
    q('[data-act="next"]').disabled = win[1] >= LAST;
  }

  function clearSeries(message) {
    ["ch-marks", "ch-spans", "ch-grid", "ch-yaxis", "ch-axis", "ch-gaps"].forEach(function (c) { q("." + c).innerHTML = ""; });
    q(".ch-envelope").setAttribute("d", "");
    [sub, q(".ch-pct"), q(".ch-boll"), q(".ch-ma"), q(".ch-ema"), q(".ch-now"), q(".ch-latest"), q(".ch-prev"), q(".ch-meas")]
      .forEach(function (el) { setHidden(el, true); });
    if (message) q(".ch-marks").innerHTML = '<text class="ch-empty" x="' + ((W + PAD_L) / 2) + '" y="' + (H / 2) +
      '" text-anchor="middle">' + esc(message) + "</text>";
    q("[data-val]").textContent = "–"; q("[data-chg]").textContent = ""; q("[data-ohlc]").innerHTML = "";
    q("[data-when]").textContent = "";
  }

  function drawSeries(win) {
    var w0 = win[0], w1 = win[1], wspan = (w1 - w0) || 1, iv = interval(win);
    var raw = bucket(win, iv), n = raw.length;
    if (!n) { view = null; clearSeries(filterOn() ? "No readings match the filter in this range" : "No data in this range"); return; }
    var refVal = raw[0].o;
    var pts = rebase(raw, refVal);

    function X(t) { return PAD_L + Math.max(0, Math.min(1, (t - w0) / wspan)) * (W - PAD_L); }
    function XC(p) { return X(Math.min(p.t + iv / 2, Math.max(p.t, w1))); }
    var gapAfter = [];
    for (var gi2 = 0; gi2 < n; gi2++) gapAfter.push(gi2 < n - 1 && raw[gi2 + 1].t - raw[gi2].t > iv * 1.5);

    var prevPts = null;
    if (S.prev) {
      prevPts = rebase(bucket([w0 - wspan, w1 - wspan], iv), refVal).map(function (p) {
        var o = {}; for (var k in p) o[k] = p[k]; o.t = p.t + wspan; return o; });
    }

    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < n; i++) { if (pts[i].l < lo) lo = pts[i].l; if (pts[i].h > hi) hi = pts[i].h; }
    if (prevPts) prevPts.forEach(function (p) { if (p.m < lo) lo = p.m; if (p.m > hi) hi = p.m; });
    var pad = (hi - lo || 1) * 0.10, baseLo = lo - pad, baseHi = hi + pad;
    var baseSpan = baseHi - baseLo, baseMid = (baseLo + baseHi) / 2;
    var ySpan = baseSpan * S.yZoom, yMid = baseMid + S.yOffset * baseSpan;
    var yLo = yMid - ySpan / 2, yHi = yMid + ySpan / 2;
    var canLog = yLo > 0 && !S.pctChange;
    var useLog = S.logY && canLog;
    var logLo = useLog ? Math.log(yLo) : 0, logHi = useLog ? Math.log(yHi) : 0;
    function Y(v) {
      if (useLog) {
        var lv = Math.log(Math.max(v, yLo * 0.001));
        return PAD_T + (H - PAD_T - PAD_B) * (1 - (lv - logLo) / (logHi - logLo));
      }
      return PAD_T + (H - PAD_T - PAD_B) * (1 - (v - yLo) / (yHi - yLo));
    }
    var bw = Math.max(1.2, Math.min(28, iv / wspan * (W - PAD_L) * 0.62));

    var g = "", yt = "";
    function yLine(v) {
      var yy = Y(v); if (yy < PAD_T || yy > H - PAD_B) return;
      g += '<line class="ch-gl" x1="' + PAD_L + '" y1="' + yy.toFixed(1) + '" x2="' + W + '" y2="' + yy.toFixed(1) + '"/>';
      yt += '<text class="ch-ytick" x="' + (PAD_L - 6) + '" y="' + (yy + 3.5).toFixed(1) + '" text-anchor="end">' + num(v) + "</text>";
    }
    if (useLog) {
      for (var d = Math.floor(Math.log10(yLo)); d <= Math.ceil(Math.log10(yHi)); d++)
        [1, 2, 5].forEach(function (mant) { var v = mant * Math.pow(10, d); if (v >= yLo && v <= yHi) yLine(v); });
    } else {
      var step = niceStep(yHi - yLo, 5);
      for (var v2 = Math.ceil(yLo / step) * step; v2 <= yHi; v2 += step) yLine(v2);
    }

    // Holes in the data, shaded and labelled so they are not mistaken for a flat market.
    var gp = "";
    GAPS.forEach(function (gap) {
      if (gap.b < w0 || gap.a > w1) return;
      var xa = X(gap.a), xb = X(gap.b);
      gp += '<rect class="ch-gap" x="' + xa.toFixed(1) + '" y="' + PAD_T + '" width="' + Math.max(1, xb - xa).toFixed(1) +
            '" height="' + (H - PAD_T - PAD_B) + '"/>';
      if (xb - xa > 70) gp += '<text class="ch-gaplabel" x="' + ((xa + xb) / 2).toFixed(1) + '" y="' + (PAD_T + 16) +
            '" text-anchor="middle">No data, ' + duration(gap.b - gap.a) + "</text>";
    });
    q(".ch-gaps").innerHTML = gp;

    function linePath(vals, list) {
      var s = "", on = false;
      for (var k = 0; k < vals.length; k++) {
        if (vals[k] === null) { on = false; continue; }
        s += (on ? "L" : "M") + XC(list[k]).toFixed(1) + "," + Y(vals[k]).toFixed(1);
        on = !(list === pts && gapAfter[k]);
      }
      return s;
    }
    function segments() {
      var out = [], cur = [];
      for (var k = 0; k < n; k++) { cur.push(k); if (gapAfter[k] || k === n - 1) { out.push(cur); cur = []; } }
      return out;
    }

    var marks = "", env = "";
    var means = pts.map(function (p) { return p.m; });
    if (S.type === "candle" || S.type === "bar") {
      for (var k = 0; k < n; k++) {
        var p = pts[k], x = XC(p), cls = p.c >= p.o ? "ch-up" : "ch-down";
        marks += '<line class="' + cls + ' ch-wick" x1="' + x.toFixed(1) + '" y1="' +
                 Y(p.h).toFixed(1) + '" x2="' + x.toFixed(1) + '" y2="' + Y(p.l).toFixed(1) + '"/>';
        if (S.type === "candle") {
          var top = Y(Math.max(p.o, p.c)), bot = Y(Math.min(p.o, p.c));
          marks += '<rect class="' + cls + ' ch-body" x="' + (x - bw / 2).toFixed(1) +
                   '" y="' + top.toFixed(1) + '" width="' + bw.toFixed(1) +
                   '" height="' + Math.max(1, bot - top).toFixed(1) + '"/>';
        } else {
          marks += '<line class="' + cls + ' ch-tick2" x1="' + (x - bw / 2).toFixed(1) +
                   '" y1="' + Y(p.o).toFixed(1) + '" x2="' + x.toFixed(1) + '" y2="' +
                   Y(p.o).toFixed(1) + '"/><line class="' + cls + ' ch-tick2" x1="' + x.toFixed(1) +
                   '" y1="' + Y(p.c).toFixed(1) + '" x2="' + (x + bw / 2).toFixed(1) +
                   '" y2="' + Y(p.c).toFixed(1) + '"/>';
        }
      }
    } else if (S.type === "baseline") {
      var baseVal = means.reduce(function (a, b) { return a + b; }, 0) / (means.length || 1);
      var up = "", down = "";
      segments().forEach(function (seg) {
        var f = baselineFills(seg.map(function (k) { return pts[k]; }), XC, Y, baseVal);
        up += f.up; down += f.down;
      });
      marks = '<path class="ch-baseline-up" d="' + up + '"/>' +
              '<path class="ch-baseline-down" d="' + down + '"/>' +
              '<line class="ch-baseline-ref" x1="' + PAD_L + '" x2="' + W + '" y1="' + Y(baseVal).toFixed(1) +
              '" y2="' + Y(baseVal).toFixed(1) + '"/>' +
              '<path class="ch-line" d="' + linePath(means, pts) + '"/>';
    } else {
      var band = "";
      segments().forEach(function (seg) {
        var a0 = seg[0], a1 = seg[seg.length - 1], line = "";
        seg.forEach(function (k, j) { line += (j ? "L" : "M") + XC(pts[k]).toFixed(1) + "," + Y(pts[k].m).toFixed(1); });
        if (S.type === "area")
          env += "M" + XC(pts[a0]).toFixed(1) + "," + (H - PAD_B) + "L" + line.slice(1) +
                 "L" + XC(pts[a1]).toFixed(1) + "," + (H - PAD_B) + "Z";
        if (seg.some(function (k) { return pts[k].n > 1; })) {
          var u = "", dn = "";
          seg.forEach(function (k, j) { u += (j ? "L" : "M") + XC(pts[k]).toFixed(1) + "," + Y(pts[k].h).toFixed(1); });
          for (var b2 = seg.length - 1; b2 >= 0; b2--) dn += "L" + XC(pts[seg[b2]]).toFixed(1) + "," + Y(pts[seg[b2]].l).toFixed(1);
          band += u + dn + "Z";
        }
      });
      marks = (band ? '<path class="ch-range" d="' + band + '"/>' : "") +
              '<path class="ch-line" d="' + linePath(means, pts) + '"/>';
    }
    q(".ch-envelope").setAttribute("d", env);
    q(".ch-marks").innerHTML = marks;
    root.classList.toggle("ch-priced", colourByPrice(raw, refVal, Y));
    q(".ch-grid").innerHTML = S.grid ? g : ""; q(".ch-yaxis").innerHTML = yt;

    var prevEl = q(".ch-prev");
    setHidden(prevEl, !prevPts || !prevPts.length);
    if (prevPts && prevPts.length) {
      var pd = "";
      prevPts.forEach(function (p, k) {
        var brk = k && p.t - prevPts[k - 1].t > iv * 1.5;
        pd += (k && !brk ? "L" : "M") + XC(p).toFixed(1) + "," + Y(p.m).toFixed(1);
      });
      prevEl.setAttribute("d", pd);
    }

    var win2 = Math.min(24, Math.max(2, n >> 2));
    var maEl = q(".ch-ma"), emEl = q(".ch-ema");
    setHidden(maEl, !S.ma); setHidden(emEl, !S.ema);
    if (S.ma) maEl.setAttribute("d", linePath(sma(means, win2), pts));
    if (S.ema) emEl.setAttribute("d", linePath(ema(means, win2), pts));

    setHidden(q(".ch-pct"), !S.pct);
    if (S.pct) {
      var sorted = means.slice().sort(function (x1, y1) { return x1 - y1; });
      var p10 = quantile(sorted, 0.10), p90 = quantile(sorted, 0.90);
      q(".ch-pctband").setAttribute("d", "M" + PAD_L + "," + Y(p90).toFixed(1) +
        "L" + W + "," + Y(p90).toFixed(1) + "L" + W + "," + Y(p10).toFixed(1) +
        "L" + PAD_L + "," + Y(p10).toFixed(1) + "Z");
    }

    var bollGroup = q(".ch-boll");
    setHidden(bollGroup, !S.boll);
    if (S.boll) {
      var smaLine = sma(means, win2), sd = stddev(means, win2);
      var upper = smaLine.map(function (v, i3) { return v === null || sd[i3] === null ? null : v + 2 * sd[i3]; });
      var lower = smaLine.map(function (v, i3) { return v === null || sd[i3] === null ? null : v - 2 * sd[i3]; });
      var up2 = "", dn2 = "", started = false;
      for (var bi = 0; bi < n; bi++) {
        if (upper[bi] === null) continue;
        up2 += (started ? "L" : "M") + XC(pts[bi]).toFixed(1) + "," + Y(upper[bi]).toFixed(1); started = true;
      }
      started = false;
      for (var bj = n - 1; bj >= 0; bj--) {
        if (lower[bj] === null) continue;
        dn2 += (started ? "L" : "M") + XC(pts[bj]).toFixed(1) + "," + Y(lower[bj]).toFixed(1); started = true;
      }
      q(".ch-bollband").setAttribute("d", up2 && dn2 ? up2 + dn2.replace("M", "L") + "Z" : "");
      q(".ch-bollmid").setAttribute("d", linePath(smaLine, pts));
    }

    var sp = "";
    (CFG.bands || []).forEach(function (bd) {
      if (bd.b < w0 || bd.a > w1) return;
      var xa = X(bd.a), xb = X(bd.b);
      sp += '<rect class="ch-span" x="' + xa.toFixed(1) + '" y="' + PAD_T +
            '" width="' + Math.max(xb - xa, 2).toFixed(1) + '" height="' + (H - PAD_T - PAD_B) + '" rx="3"/>';
      if (bd.label && xb - xa > 60) sp += '<text class="ch-spanlabel" x="' + ((xa + xb) / 2).toFixed(1) + '" y="' +
        (H - PAD_B - 8) + '" text-anchor="middle">' + esc(bd.label) + "</text>";
    });
    q(".ch-spans").innerHTML = sp;
    var ng = q(".ch-now");
    if (CFG.now && CFG.now > w0 && CFG.now < w1) {
      var nx = X(CFG.now), nl = q(".ch-nowline");
      nl.setAttribute("x1", nx); nl.setAttribute("x2", nx);
      nl.setAttribute("y1", PAD_T); nl.setAttribute("y2", H - PAD_B); setHidden(ng, false);
    } else setHidden(ng, true);

    var ticks = timeTicks(w0, w1, W < 600 ? 4 : 8), ax = "", xg = "";
    ticks.forEach(function (tk) {
      var tx = X(tk.t);
      if (tx < PAD_L + 2 || tx > W - 2) return;
      xg += '<line class="ch-gl ch-xgl' + (tk.major ? " ch-xmajor" : "") + '" x1="' + tx.toFixed(1) + '" y1="' + PAD_T +
            '" x2="' + tx.toFixed(1) + '" y2="' + (H - PAD_B) + '"/>';
      ax += '<text class="ch-tick' + (tk.major ? " ch-tick-major" : "") + '" x="' + tx.toFixed(1) + '" y="' + (H - 8) +
            '" text-anchor="' + (tx > W - 30 ? "end" : "middle") + '">' + esc(tk.label) + "</text>";
    });
    if (S.grid) q(".ch-grid").innerHTML += xg;
    q(".ch-axis").innerHTML = ax;

    setHidden(sub, !S.spread);
    if (S.spread) {
      var mx = 0; pts.forEach(function (p) { mx = Math.max(mx, p.h - p.l); }); mx = mx || 1;
      var sb = "";
      for (var s2 = 0; s2 < n; s2++) {
        var hg = (pts[s2].h - pts[s2].l) / mx * (SUB_H - 18);
        sb += '<rect class="ch-sbar" x="' + (XC(pts[s2]) - bw / 2).toFixed(1) + '" y="' +
              (SUB_H - 4 - hg).toFixed(1) + '" width="' + bw.toFixed(1) +
              '" height="' + Math.max(0.5, hg).toFixed(1) + '"/>';
      }
      q(".ch-subbars").innerHTML = sb;
    }

    q("[data-iv]").textContent = (iv >= DAY ? (iv === DAY ? "daily" : iv / DAY + "-day") : iv === HOUR ? "hourly" : iv > HOUR ? iv / HOUR + "-hour" : "half-hourly") + " averages";

    var latest = pts[n - 1], latestY = Math.max(PAD_T, Math.min(H - PAD_B, Y(latest.m)));
    var latestLine = q(".ch-latest-line");
    latestLine.setAttribute("x1", PAD_L); latestLine.setAttribute("x2", W);
    latestLine.setAttribute("y1", latestY); latestLine.setAttribute("y2", latestY);
    q(".ch-latest-badge").setAttribute("x", W - 84); q(".ch-latest-badge").setAttribute("y", latestY - 10);
    q(".ch-latest-text").setAttribute("x", W - 43); q(".ch-latest-text").setAttribute("y", latestY + 4);
    q(".ch-latest-text").textContent = num(latest.m); setHidden(q(".ch-latest"), false);

    view = { pts: pts, raw: raw, X: X, XC: XC, Y: Y, n: n, fine: (w1 - w0) <= 3 * DAY, win: win, iv: iv,
      yLo: yLo, yHi: yHi, baseLo: baseLo, baseHi: baseHi, canLog: canLog, ref: refVal, prev: prevPts };
    readout(n - 1);
    if (measured) drawMeasure(measured.a, measured.b);
    else setHidden(q(".ch-meas"), true);

    var logBtn = q('[data-act="log"]');
    if (logBtn) {
      logBtn.disabled = !canLog;
      if (!canLog && S.logY) { S.logY = false; logBtn.classList.remove("on"); logBtn.setAttribute("aria-pressed", "false"); }
    }
  }

  // Splits a line into filled polygons above and below a reference value,
  // interpolating the crossing point so the fill boundary sits exactly on
  // the baseline rather than jumping at candle edges.
  function baselineFills(pts, X, Y, base) {
    var up = "", down = "", By = Y(base);
    for (var i = 0; i < pts.length - 1; i++) {
      var x1 = X(pts[i]), x2 = X(pts[i + 1]), v1 = pts[i].m, v2 = pts[i + 1].m;
      var y1 = Y(v1), y2 = Y(v2);
      if ((v1 >= base && v2 >= base) || (v1 <= base && v2 <= base)) {
        var seg = "M" + x1.toFixed(1) + "," + By.toFixed(1) + "L" + x1.toFixed(1) + "," + y1.toFixed(1) +
                  "L" + x2.toFixed(1) + "," + y2.toFixed(1) + "L" + x2.toFixed(1) + "," + By.toFixed(1) + "Z";
        if (v1 + v2 >= base * 2) up += seg; else down += seg;
      } else {
        var t = (base - v1) / ((v2 - v1) || 1), xm = x1 + (x2 - x1) * t;
        var seg1 = "M" + x1.toFixed(1) + "," + By.toFixed(1) + "L" + x1.toFixed(1) + "," + y1.toFixed(1) +
                    "L" + xm.toFixed(1) + "," + By.toFixed(1) + "Z";
        var seg2 = "M" + xm.toFixed(1) + "," + By.toFixed(1) + "L" + x2.toFixed(1) + "," + y2.toFixed(1) +
                    "L" + x2.toFixed(1) + "," + By.toFixed(1) + "Z";
        if (v1 >= base) { up += seg1; down += seg2; } else { down += seg1; up += seg2; }
      }
    }
    return { up: up, down: down };
  }

  // ---- navigator: the whole history, with the visible window on top --------
  var navPts = null, navMeta = null;
  function drawNav(win) {
    if (!P.length) return;
    var span = (LAST - FIRST) || 1;
    function NX(t) { return PAD_L + (t - FIRST) / span * (W - PAD_L); }
    if (!navPts || navMeta.utc !== S.utc) {
      var iv = Math.max(HALF, Math.ceil(span / 420 / HALF) * HALF), out = [], cur = null;
      for (var i = 0; i < P.length; i++) {
        var slot = Math.floor(P[i].t / iv) * iv;
        if (!cur || cur.t !== slot) { cur = { t: slot, s: 0, n: 0 }; out.push(cur); }
        cur.s += P[i].v; cur.n++;
      }
      var lo = Infinity, hi = -Infinity;
      out.forEach(function (p) { p.m = p.s / p.n; if (p.m < lo) lo = p.m; if (p.m > hi) hi = p.m; });
      navPts = out; navMeta = { iv: iv, lo: lo, hi: hi, utc: S.utc };
      function NY(v) { return NAV_H - 3 - (v - lo) / ((hi - lo) || 1) * (NAV_H - 18); }
      var line = "", area = "", segStart = 0;
      out.forEach(function (p, k) {
        var brk = k && p.t - out[k - 1].t > iv * 1.5;
        if (brk) { area += "L" + NX(out[k - 1].t + iv).toFixed(1) + "," + NAV_H + "Z"; segStart = k; }
        var x = NX(Math.min(p.t + iv / 2, LAST)).toFixed(1), y = NY(p.m).toFixed(1);
        line += (k && !brk ? "L" : "M") + x + "," + y;
        area += (k === segStart ? "M" + x + "," + NAV_H + "L" : "L") + x + "," + y;
      });
      area += "L" + NX(LAST).toFixed(1) + "," + NAV_H + "Z";
      q(".ch-navline").setAttribute("d", line);
      q(".ch-navarea").setAttribute("d", area);
      var tk = "";
      timeTicks(FIRST, LAST, W < 600 ? 4 : 10).forEach(function (t) {
        var x = NX(t.t);
        tk += '<line class="ch-navtick" x1="' + x.toFixed(1) + '" x2="' + x.toFixed(1) + '" y1="0" y2="' + NAV_H + '"/>' +
              '<text class="ch-navlabel' + (t.major ? " ch-tick-major" : "") + '" x="' + (x + 4).toFixed(1) + '" y="11">' + esc(t.label) + "</text>";
      });
      q(".ch-navticks").innerHTML = tk;
      var gp = "";
      GAPS.forEach(function (g) {
        gp += '<rect class="ch-gap" x="' + NX(g.a).toFixed(1) + '" y="0" width="' + Math.max(1, NX(g.b) - NX(g.a)).toFixed(1) + '" height="' + NAV_H + '"/>';
      });
      q(".ch-navgaps").innerHTML = gp;
    }
    var xa = NX(win[0]), xb = Math.max(NX(win[1]), xa + 3);
    q(".ch-navshade").setAttribute("d", "M" + PAD_L + ",0H" + xa.toFixed(1) + "V" + NAV_H + "H" + PAD_L + "Z" +
      "M" + xb.toFixed(1) + ",0H" + W + "V" + NAV_H + "H" + xb.toFixed(1) + "Z");
    var wr = q(".ch-navwin");
    wr.setAttribute("x", xa.toFixed(1)); wr.setAttribute("width", (xb - xa).toFixed(1)); wr.setAttribute("height", NAV_H - 2);
    var ha = q(".ch-navh-a"), hb = q(".ch-navh-b");
    ha.setAttribute("x", (xa - 3).toFixed(1)); hb.setAttribute("x", (xb - 3).toFixed(1));
    ha.setAttribute("height", NAV_H - 20); hb.setAttribute("height", NAV_H - 20);
  }

  var navDrag = null;
  function navT(e) {
    var r = nav.getBoundingClientRect(), vx = (e.clientX - r.left) / r.width * W;
    return FIRST + Math.max(0, Math.min(1, (vx - PAD_L) / (W - PAD_L))) * (LAST - FIRST);
  }
  nav.addEventListener("pointerdown", function (e) {
    var win = windowMs(), t = navT(e), span = win[1] - win[0];
    var r = nav.getBoundingClientRect(), tol = 10 / r.width * W / (W - PAD_L) * (LAST - FIRST);
    var mode = Math.abs(t - win[0]) < tol ? "a" : Math.abs(t - win[1]) < tol ? "b" :
               (t > win[0] && t < win[1]) ? "move" : "jump";
    if (mode === "jump") { setWin(t - span / 2, t + span / 2); mode = "move"; win = windowMs(); }
    navDrag = { mode: mode, t: t, win: win };
    nav.setPointerCapture(e.pointerId);
  });
  nav.addEventListener("pointermove", function (e) {
    var t = navT(e);
    if (!navDrag) {
      var win = windowMs(), r = nav.getBoundingClientRect(), tol = 10 / r.width * W / (W - PAD_L) * (LAST - FIRST);
      nav.style.cursor = (Math.abs(t - win[0]) < tol || Math.abs(t - win[1]) < tol) ? "ew-resize" :
        (t > win[0] && t < win[1]) ? "grab" : "pointer";
      return;
    }
    var d = t - navDrag.t, w = navDrag.win, minSpan = 2 * HOUR;
    if (navDrag.mode === "move") S.win = clampWin(w[0] + d, w[1] + d);
    else if (navDrag.mode === "a") S.win = [Math.max(FIRST, Math.min(w[0] + d, w[1] - minSpan)), w[1]];
    else S.win = [w[0], Math.min(LAST, Math.max(w[1] + d, w[0] + minSpan))];
    measured = null; draw();
  });
  nav.addEventListener("pointerup", function () { navDrag = null; });

  // ---- key statistics and period changes ------------------------------------
  function mean(list) { var s = 0; list.forEach(function (p) { s += p.v; }); return list.length ? s / list.length : null; }
  function avgBetween(a, b) { var s = 0, c = 0;
    for (var i = 0; i < P.length; i++) { var t = P[i].t; if (t >= a && t < b && keep(t)) { s += P[i].v; c++; } }
    return c ? s / c : null; }
  function row(k, v, sub) {
    return '<div class="ch-ks"><dt>' + k + "</dt><dd>" + v + (sub ? "<small>" + sub + "</small>" : "") + "</dd></div>";
  }
  function keyStats(win) {
    var box = q("[data-keystats]"), pts = rawIn(win);
    if (!pts.length) { box.innerHTML = '<p class="ch-ks-empty">No readings in this range.</p>'; return; }
    var vals = pts.map(function (p) { return p.v; }), sorted = vals.slice().sort(function (a, b) { return a - b; });
    var hiP = pts[0], loP = pts[0];
    pts.forEach(function (p) { if (p.v > hiP.v) hiP = p; if (p.v < loP.v) loP = p; });
    var avg = mean(pts), sq = 0; vals.forEach(function (v) { sq += (v - avg) * (v - avg); });
    var sd = Math.sqrt(sq / vals.length);
    var last = pts[pts.length - 1], first = pts[0];

    // Lowest and highest 4-hour averages over contiguous half-hours: the
    // cheapest or cleanest slot a 4-hour job could have used in this range.
    var best = null, worst = null, run = [];
    for (var i = 0; i < pts.length; i++) {
      if (run.length && pts[i].t - run[run.length - 1].t !== HALF) run = [];
      run.push(pts[i]); if (run.length > 8) run.shift();
      if (run.length === 8) {
        var m = mean(run);
        if (!best || m < best.m) best = { m: m, t: run[0].t };
        if (!worst || m > worst.m) worst = { m: m, t: run[0].t };
      }
    }
    var expected = Math.floor((win[1] - win[0]) / HALF) + 1, cover = pts.length / expected * 100;
    var below = rank(sorted, last.v) / sorted.length * 100;
    var allPct = rank(ALL_SORTED, last.v) / (ALL_SORTED.length || 1) * 100;
    var yr = rawIn([LAST - 365 * DAY, LAST]).map(function (p) { return p.v; });
    var yLo = Math.min.apply(null, yr), yHi = Math.max.apply(null, yr);
    var mark = yHi > yLo ? (last.v - yLo) / (yHi - yLo) * 100 : 50;
    var d1 = avgBetween(LAST - DAY, LAST + 1), d7 = avgBetween(LAST - 7 * DAY, LAST + 1), d30 = avgBetween(LAST - 30 * DAY, LAST + 1);
    var dash = "–", f = filterText();

    box.innerHTML =
      '<h3 class="ch-ks-title">Statistics for the selected range' + (f ? ", " + esc(f) : "") + "</h3><dl>" +
      row("Latest", withUnit(plain(last.v)), when(last.t, true)) +
      row("Range open", withUnit(plain(first.v)), when(first.t, true)) +
      row("High", withUnit(plain(hiP.v)), when(hiP.t, true)) +
      row("Low", withUnit(plain(loP.v)), when(loP.t, true)) +
      row("Average", withUnit(plain(avg))) +
      row("Median", withUnit(plain(quantile(sorted, 0.5)))) +
      row("P10 – P90", plain(quantile(sorted, 0.1)) + " – " + plain(quantile(sorted, 0.9))) +
      row("Standard deviation", plain(sd), avg ? (sd / Math.abs(avg) * 100).toFixed(0) + "% of average" : "") +
      row("High ÷ low", loP.v > 0 ? (hiP.v / loP.v).toFixed(1) + "×" : dash, "High − low " + plain(hiP.v - loP.v)) +
      row("Lowest 4 h average", best ? withUnit(plain(best.m)) : dash, best ? "from " + when(best.t, true) : "needs 4 unbroken hours") +
      row("Highest 4 h average", worst ? withUnit(plain(worst.m)) : dash, worst ? "from " + when(worst.t, true) : "") +
      row("Latest vs range", below.toFixed(0) + "%", "of readings in range are lower") +
      row("Latest vs all history", allPct.toFixed(0) + "%", "of " + ALL_SORTED.length.toLocaleString("en-GB") + " readings are lower") +
      '<div class="ch-ks ch-ks-wide"><dt>12-month range</dt><dd><span class="ch-yr"><span>' + plain(yLo) +
        '</span><span class="ch-yrbar"><i style="left:' + Math.max(0, Math.min(100, mark)).toFixed(1) + '%"></i></span><span>' +
        plain(yHi) + "</span></span></dd></div>" +
      row("24 h average", d1 === null ? dash : withUnit(plain(d1)), "to the latest reading") +
      row("7-day average", d7 === null ? dash : withUnit(plain(d7))) +
      row("30-day average", d30 === null ? dash : withUnit(plain(d30))) +
      row("Coverage", cover.toFixed(1) + "%", pts.length.toLocaleString("en-GB") + " of " + expected.toLocaleString("en-GB") + " half-hours" +
        (f ? " (filter applied)" : "")) +
      "</dl>";
  }

  // Change in the 24-hour average from the start of each period to now. A
  // single half-hour is too noisy to compare: one spike would decide it.
  function perfStrip() {
    var box = q("[data-perf]"), now = avgBetween(LAST - DAY, LAST + 1), out = "";
    Object.keys(CFG.ranges).forEach(function (key) {
      var w = rangeWin(key), then = avgBetween(w[0], w[0] + DAY), txt = "–", cls = "";
      if (now !== null && then !== null && key !== "1D") {
        var ch = then ? (now / then - 1) * 100 : 0;
        txt = pctFmt.format(ch) + "%"; cls = ch > 0.05 ? " ch-rise" : ch < -0.05 ? " ch-fall" : "";
      } else if (key === "1D" && now !== null) {
        var y = avgBetween(LAST - 2 * DAY, LAST - DAY);
        if (y) { var c1 = (now / y - 1) * 100; txt = pctFmt.format(c1) + "%"; cls = c1 > 0.05 ? " ch-rise" : c1 < -0.05 ? " ch-fall" : ""; }
      }
      var label = root.querySelector('.ch-ranges [data-r="' + key + '"]');
      out += '<button type="button" class="ch-pf' + (!S.win && S.range === key ? " on" : "") + '" data-pr="' + key + '"><span>' +
        (label ? label.textContent : key) + '</span><b class="' + cls.trim() + '">' + txt + "</b></button>";
    });
    box.innerHTML = '<span class="ch-pf-title" title="24-hour average now compared with the 24 hours at the start of each period' +
      (filterOn() ? ", with the filter applied" : "") + '">Change in 24 h average</span>' + out;
    box.querySelectorAll("[data-pr]").forEach(function (b) {
      b.addEventListener("click", function () { pickRange(b.dataset.pr); });
    });
  }

  // ---- distributions --------------------------------------------------------
  // The distribution behind the line: how often the series actually sits at
  // each level within the selected range, independent of when.
  function drawHistogram() {
    var win = windowMs(), vals = rawIn(win).map(function (p) { return p.v; });
    [sub, q(".ch-pct"), q(".ch-boll"), q(".ch-ma"), q(".ch-ema"), q(".ch-now"), q(".ch-latest"), q("[data-tip]"), q(".ch-prev"), q(".ch-meas"), q("[data-key]")]
      .forEach(function (el) { setHidden(el, true); });
    q(".ch-spans").innerHTML = ""; q(".ch-gaps").innerHTML = ""; q(".ch-envelope").setAttribute("d", "");
    q("[data-chg]").textContent = "";
    if (!vals.length) { clearSeries("No data in this range"); return; }
    var sorted = vals.slice().sort(function (a, b) { return a - b; });
    var lo = sorted[0], hi = sorted[sorted.length - 1], span = (hi - lo) || 1;
    var bins = Math.max(10, Math.min(40, Math.round(Math.sqrt(vals.length))));
    var counts = new Array(bins).fill(0);
    vals.forEach(function (v) { counts[Math.min(bins - 1, Math.floor((v - lo) / span * bins))]++; });
    var maxCount = 0; counts.forEach(function (c) { if (c > maxCount) maxCount = c; }); maxCount = maxCount || 1;

    function BX(i) { return PAD_L + (i / bins) * (W - PAD_L); }
    function BY(c) { return PAD_T + (H - PAD_T - PAD_B) * (1 - c / maxCount); }
    var bw = (W - PAD_L) / bins * 0.86, gap = (W - PAD_L) / bins * 0.07;

    var g = "", yt = "", step = niceStep(maxCount, 5) || 1;
    for (var v2 = 0; v2 <= maxCount; v2 += step) {
      var yy = BY(v2);
      g += '<line class="ch-gl" x1="' + PAD_L + '" y1="' + yy.toFixed(1) + '" x2="' + W + '" y2="' + yy.toFixed(1) + '"/>';
      yt += '<text class="ch-ytick" x="' + (PAD_L - 6) + '" y="' + (yy + 3.5).toFixed(1) + '" text-anchor="end">' + Math.round(v2) + "</text>";
    }
    q(".ch-grid").innerHTML = S.grid ? g : ""; q(".ch-yaxis").innerHTML = yt;

    var bars = "";
    for (var b = 0; b < bins; b++) {
      var bx = BX(b) + gap, by = BY(counts[b]);
      bars += '<rect class="ch-hbar" x="' + bx.toFixed(1) + '" y="' + by.toFixed(1) +
              '" width="' + bw.toFixed(1) + '" height="' + Math.max(0.5, H - PAD_B - by).toFixed(1) +
              '" data-bin="' + b + '"/>';
    }
    q(".ch-marks").innerHTML = bars;

    function VX(v) { return PAD_L + (v - lo) / span * (W - PAD_L); }
    var med = quantile(sorted, 0.5), p10v = quantile(sorted, 0.10), p90v = quantile(sorted, 0.90);
    var refs = "";
    [[p10v, "P10"], [med, "Median"], [p90v, "P90"]].forEach(function (mk) {
      var mx = VX(mk[0]);
      refs += '<line class="ch-hist-ref" x1="' + mx.toFixed(1) + '" x2="' + mx.toFixed(1) +
              '" y1="' + PAD_T + '" y2="' + (H - PAD_B) + '"/><text class="ch-spanlabel" x="' + (mx + 4).toFixed(1) +
              '" y="' + (PAD_T + 12) + '">' + mk[1] + " " + num(mk[0]) + "</text>";
    });
    q(".ch-spans").innerHTML = refs;

    var ax = "";
    for (var xi = 0; xi <= 4; xi++) {
      var vv = lo + span * xi / 4;
      ax += '<text class="ch-tick" x="' + VX(vv).toFixed(1) + '" y="' + (H - 8) +
            '" text-anchor="' + (xi === 0 ? "start" : xi === 4 ? "end" : "middle") + '">' + num(vv) + "</text>";
    }
    q(".ch-axis").innerHTML = ax;

    q("[data-ohlc]").innerHTML = st("Min", num(lo)) + st("P10", num(p10v)) + st("Median", num(med)) +
      st("P90", num(p90v)) + st("Max", num(hi));
    q("[data-val]").textContent = vals.length.toLocaleString("en-GB") + " readings";
    q("[data-when]").textContent = when(win[0], false) + " – " + when(win[1], false);
    q("[data-iv]").textContent = bins + " bins";

    var edges = []; for (var eb = 0; eb < bins; eb++) edges.push([lo + span * eb / bins, lo + span * (eb + 1) / bins]);
    histView = { lo: lo, span: span, bins: bins, counts: counts, edges: edges };
  }

  // Seasonality: when the series is typically cheap or dirty, which a
  // continuous time axis over a long range cannot show at a glance.
  function drawHeatmap() {
    var win = windowMs();
    var cells = [];
    for (var d = 0; d < 7; d++) { var r0 = []; for (var h0 = 0; h0 < 24; h0++) r0.push({ sum: 0, n: 0 }); cells.push(r0); }
    rawIn(win).forEach(function (p) {
      var z = zp(p.t), cell = cells[(z.wd + 6) % 7][z.h]; cell.sum += p.v; cell.n++;
    });
    var lo = Infinity, hi = -Infinity;
    for (var r2 = 0; r2 < 7; r2++) for (var c = 0; c < 24; c++) {
      var cc = cells[r2][c]; if (cc.n) { cc.mean = cc.sum / cc.n; if (cc.mean < lo) lo = cc.mean; if (cc.mean > hi) hi = cc.mean; }
    }
    [sub, q(".ch-pct"), q(".ch-boll"), q(".ch-ma"), q(".ch-ema"), q(".ch-now"), q(".ch-latest"), q("[data-tip]"), q(".ch-prev"), q(".ch-meas")]
      .forEach(function (el) { setHidden(el, true); });
    q(".ch-envelope").setAttribute("d", ""); q(".ch-gaps").innerHTML = ""; q("[data-chg]").textContent = "";
    if (!isFinite(lo)) { clearSeries("No data in this range"); return; }
    var span = (hi - lo) || 1;
    var plotW = W - PAD_L, plotH = H - PAD_T - PAD_B, cw = plotW / 24, ch2 = plotH / 7;
    var DOWS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    var rects = "", yt = "";
    for (var row2 = 0; row2 < 7; row2++) {
      yt += '<text class="ch-ytick" x="' + (PAD_L - 8) + '" y="' + (PAD_T + row2 * ch2 + ch2 / 2 + 4).toFixed(1) +
            '" text-anchor="end">' + DOWS[row2] + "</text>";
      for (var col = 0; col < 24; col++) {
        var cellv = cells[row2][col], x = PAD_L + col * cw, y = PAD_T + row2 * ch2;
        if (cellv.n) {
          var pct = 10 + ((cellv.mean - lo) / span) * 80;
          rects += '<rect class="ch-hmcell" x="' + x.toFixed(1) + '" y="' + y.toFixed(1) +
                   '" width="' + (cw - 1.6).toFixed(1) + '" height="' + (ch2 - 1.6).toFixed(1) +
                   '" rx="2" style="fill:color-mix(in srgb, var(--series) ' + pct.toFixed(0) +
                   '%, var(--bg))" data-r="' + row2 + '" data-c="' + col + '"/>';
        } else {
          rects += '<rect class="ch-hmcell ch-hmcell-empty" x="' + x.toFixed(1) + '" y="' + y.toFixed(1) +
                   '" width="' + (cw - 1.6).toFixed(1) + '" height="' + (ch2 - 1.6).toFixed(1) + '" rx="2"/>';
        }
      }
    }
    var ax = "";
    for (var hcol = 0; hcol < 24; hcol += 2)
      ax += '<text class="ch-tick" x="' + (PAD_L + hcol * cw + cw / 2).toFixed(1) + '" y="' + (H - 8) +
            '" text-anchor="middle">' + (hcol < 10 ? "0" + hcol : hcol) + "</text>";
    q(".ch-marks").innerHTML = rects; q(".ch-yaxis").innerHTML = yt; q(".ch-axis").innerHTML = ax;
    q(".ch-grid").innerHTML = ""; q(".ch-spans").innerHTML = "";

    q("[data-legend]").innerHTML = '<span>' + num(lo) + '</span><span class="ch-legend-bar"></span><span>' + num(hi) + '</span>';

    var filled = 0; for (var rr = 0; rr < 7; rr++) for (var cc2 = 0; cc2 < 24; cc2++) if (cells[rr][cc2].n) filled++;
    q("[data-ohlc]").innerHTML = st("Lowest hour", num(lo)) + st("Highest hour", num(hi));
    q("[data-val]").textContent = "Mean by weekday and hour";
    q("[data-when]").textContent = when(win[0], false) + " – " + when(win[1], false);
    q("[data-iv]").textContent = filled + " of 168 cells";

    heatView = { cells: cells, DOWS: DOWS };
  }

  // ---- readout --------------------------------------------------------------
  function st(k, v) { return '<span class="ch-stat"><i>' + k + "</i><b>" + v + "</b></span>"; }
  function changeText(rawM) {
    var ref = view.ref, diff = rawM - ref, pct = ref ? diff / Math.abs(ref) * 100 : 0;
    var el = q("[data-chg]");
    el.className = "ch-chg " + (diff > 0 ? "ch-rise" : diff < 0 ? "ch-fall" : "");
    el.textContent = (diff > 0 ? "▲ " : diff < 0 ? "▼ " : "") + signed(diff) + " (" + pctFmt.format(pct) + "%) since " +
      when(view.raw[0].ta, view.fine);
  }
  function readout(i) {
    var p = view.pts[i], r = view.raw[i];
    q("[data-val]").textContent = S.pctChange ? num(p.m) : withUnit(num(p.m));
    q("[data-when]").textContent = (r.n > 1 ? "Average of " + r.n + " readings from " : "") + when(r.ta, true);
    q("[data-ohlc]").innerHTML = p.h === p.l ? "" : st("Open", num(p.o)) + st("High", num(p.h)) + st("Low", num(p.l)) + st("Close", num(p.c)) +
      (view.prev ? st("Previous period", prevAt(p.t)) : "");
    changeText(r.m);
  }
  function prevAt(t) {
    var best = null, bd = Infinity;
    (view.prev || []).forEach(function (p) { var d = Math.abs(p.t - t); if (d < bd) { bd = d; best = p; } });
    return best && bd <= view.iv ? num(best.m) : "–";
  }

  function tAt(cx) {
    var r = svg.getBoundingClientRect(), vx = (cx - r.left) / r.width * W;
    return view.win[0] + Math.max(0, Math.min(1, (vx - PAD_L) / (W - PAD_L))) * (view.win[1] - view.win[0]);
  }
  function idxAt(cx) {
    if (!view) return 0;
    var t = tAt(cx), best = 0, bd = Infinity;
    for (var i = 0; i < view.n; i++) { var d = Math.abs(view.pts[i].t + view.iv / 2 - t); if (d < bd) { bd = d; best = i; } }
    return best;
  }

  // Positions the floating cursor tooltip relative to the plot, clamped so
  // it never spills outside the chart even near an edge.
  function positionTip(clientX, clientY, html) {
    var tip = q("[data-tip]"), plotRect = root.querySelector(".ch-plot").getBoundingClientRect();
    tip.innerHTML = html; setHidden(tip, false);
    var x = clientX - plotRect.left, y = clientY - plotRect.top;
    var tw = tip.offsetWidth || 160, th = tip.offsetHeight || 60;
    var left = Math.min(Math.max(8, x + 16), Math.max(8, plotRect.width - tw - 8));
    var top = Math.min(Math.max(8, y - th - 16), Math.max(8, plotRect.height - th - 8));
    tip.style.left = left + "px"; tip.style.top = top + "px";
  }

  function hoverSeries(e) {
    var i = idxAt(e.clientX), p = view.pts[i], r = view.raw[i];
    setHidden(q(".ch-cross"), false);
    var x = view.XC(p), y = view.Y(p.m);
    var vl = q(".ch-vline"), hl = q(".ch-hline");
    vl.setAttribute("x1", x); vl.setAttribute("x2", x);
    vl.setAttribute("y1", PAD_T); vl.setAttribute("y2", H - PAD_B);
    hl.setAttribute("x1", PAD_L); hl.setAttribute("x2", W);
    hl.setAttribute("y1", y); hl.setAttribute("y2", y);
    q(".ch-dot2").setAttribute("cx", x); q(".ch-dot2").setAttribute("cy", y);
    var badgeY = Math.max(PAD_T, Math.min(H - PAD_B - 20, y - 10));
    q(".ch-ybadge").setAttribute("x", W - 84); q(".ch-ybadge").setAttribute("y", badgeY);
    q(".ch-ybadge-text").setAttribute("x", W - 43); q(".ch-ybadge-text").setAttribute("y", badgeY + 14);
    q(".ch-ybadge-text").textContent = num(p.m);
    var badgeX = Math.max(PAD_L, Math.min(W - 138, x - 69));
    q(".ch-xbadge").setAttribute("x", badgeX); q(".ch-xbadge").setAttribute("y", H - PAD_B);
    q(".ch-xbadge-text").setAttribute("x", badgeX + 69); q(".ch-xbadge-text").setAttribute("y", H - PAD_B + 14);
    q(".ch-xbadge-text").textContent = when(r.ta, true);
    readout(i);
    var diff = r.m - view.ref;
    var html = "<b>" + when(r.ta, true) + (r.n > 1 ? " – " + dtf("hm", { hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date(r.tz + HALF)) : "") + "</b>" +
      (r.n > 1 ? "<i>Average</i><span>" + num(p.m) + "</span><i>Open</i><span>" + num(p.o) + "</span><i>High</i><span>" + num(p.h) +
        "</span><i>Low</i><span>" + num(p.l) + "</span><i>Close</i><span>" + num(p.c) + "</span><i>Readings</i><span>" + r.n + "</span>" :
        "<i>Value</i><span>" + num(p.m) + "</span>") +
      "<i>Since range start</i><span>" + signed(diff) + "</span>" +
      (view.prev ? "<i>Previous period</i><span>" + prevAt(p.t) + "</span>" : "");
    positionTip(e.clientX, e.clientY, html);
  }

  // Measure: the change between two points, and what happened in between.
  function drawMeasure(ia, ib) {
    if (!view) return;
    ia = Math.min(ia, view.n - 1); ib = Math.min(ib, view.n - 1);
    var a = Math.min(ia, ib), b = Math.max(ia, ib), pa = view.pts[a], pb = view.pts[b], ra = view.raw[a], rb = view.raw[b];
    var xa = view.XC(pa), xb = view.XC(pb), ya = view.Y(pa.m), yb = view.Y(pb.m);
    var g = q(".ch-meas"); setHidden(g, false);
    var band = q(".ch-measband");
    band.setAttribute("x", Math.min(xa, xb)); band.setAttribute("width", Math.max(1, Math.abs(xb - xa)));
    band.setAttribute("y", PAD_T); band.setAttribute("height", H - PAD_T - PAD_B);
    var ln = q(".ch-measline"); ln.setAttribute("x1", xa); ln.setAttribute("y1", ya); ln.setAttribute("x2", xb); ln.setAttribute("y2", yb);
    q(".ch-measa").setAttribute("cx", xa); q(".ch-measa").setAttribute("cy", ya);
    q(".ch-measb").setAttribute("cx", xb); q(".ch-measb").setAttribute("cy", yb);
    var diff = rb.m - ra.m, pct = ra.m ? diff / Math.abs(ra.m) * 100 : 0;
    g.setAttribute("class", "ch-meas " + (diff > 0 ? "ch-rise" : diff < 0 ? "ch-fall" : ""));
    var inside = rawIn([ra.ta, rb.tz]), s = 0, mn = Infinity, mxv = -Infinity;
    inside.forEach(function (p) { s += p.v; if (p.v < mn) mn = p.v; if (p.v > mxv) mxv = p.v; });
    var html = "<b>Measure</b><i>From</i><span>" + when(ra.ta, true) + "</span><i>To</i><span>" + when(rb.tz, true) +
      "</span><i>Duration</i><span>" + duration(rb.tz + HALF - ra.ta) + "</span><i>Start</i><span>" + plain(ra.m) +
      "</span><i>End</i><span>" + plain(rb.m) + "</span><i>Change</i><span>" + signed(diff) + " (" + pctFmt.format(pct) + "%)</span>" +
      (inside.length ? "<i>Average</i><span>" + plain(s / inside.length) + "</span><i>Low – high</i><span>" + plain(mn) + " – " + plain(mxv) + "</span>" : "");
    var r = svg.getBoundingClientRect();
    positionTip(r.left + Math.max(xa, xb) / W * r.width, r.top + Math.min(ya, yb) / H * r.height, html);
  }

  function hoverHistogram(e) {
    var r = svg.getBoundingClientRect(), vx = (e.clientX - r.left) / r.width * W;
    var b = Math.floor((vx - PAD_L) / (W - PAD_L) * histView.bins);
    var edge = histView.edges[b];
    root.querySelectorAll(".ch-hbar").forEach(function (bar) { bar.classList.toggle("ch-hbar-hot", +bar.dataset.bin === b); });
    if (!edge) { setHidden(q("[data-tip]"), true); return; }
    var total = 0, below = 0;
    histView.counts.forEach(function (c, k) { total += c; if (k < b) below += c; });
    var html = "<b>" + num(edge[0]) + " – " + num(edge[1]) + "</b><i>Readings</i><span>" +
      histView.counts[b] + "</span><i>Share</i><span>" +
      (histView.counts[b] / (total || 1) * 100).toFixed(1) + "%</span><i>Below this bin</i><span>" +
      (below / (total || 1) * 100).toFixed(1) + "%</span>";
    positionTip(e.clientX, e.clientY, html);
  }

  function hoverHeatmap(e) {
    var r = svg.getBoundingClientRect();
    var vx = (e.clientX - r.left) / r.width * W, vy = (e.clientY - r.top) / r.height * H;
    var col = Math.floor((vx - PAD_L) / (W - PAD_L) * 24), row3 = Math.floor((vy - PAD_T) / (H - PAD_T - PAD_B) * 7);
    if (col < 0 || col > 23 || row3 < 0 || row3 > 6) { setHidden(q("[data-tip]"), true); return; }
    var cell = heatView.cells[row3][col];
    if (!cell || !cell.n) { setHidden(q("[data-tip]"), true); return; }
    var html = "<b>" + heatView.DOWS[row3] + " " + (col < 10 ? "0" + col : col) + ":00</b><i>Average</i><span>" +
      num(cell.mean) + "</span><i>Readings</i><span>" + cell.n + "</span>";
    positionTip(e.clientX, e.clientY, html);
  }

  function zoomY(factor, fraction) {
    if (!view) return;
    fraction = Math.max(0, Math.min(1, fraction === undefined ? 0.5 : fraction));
    var baseSpan = view.baseHi - view.baseLo, oldSpan = view.yHi - view.yLo;
    var nextSpan = Math.max(baseSpan * 0.04, Math.min(baseSpan * 20, oldSpan * factor));
    var actual = nextSpan / oldSpan;
    var anchor = view.yHi - oldSpan * fraction, oldMid = (view.yLo + view.yHi) / 2;
    var nextMid = anchor + (oldMid - anchor) * actual;
    S.yZoom = nextSpan / baseSpan;
    S.yOffset = (nextMid - (view.baseLo + view.baseHi) / 2) / baseSpan;
    draw();
  }

  function panY(fraction) {
    if (!view) return;
    S.yOffset += fraction * S.yZoom;
    draw();
  }

  function step(dir) {
    var win = windowMs(), span = win[1] - win[0];
    setWin(win[0] + dir * span, win[1] + dir * span);
  }

  // ---- pointer and keyboard -------------------------------------------------
  // Plain wheel scrolls the page, as on Yahoo and Trading 212. Pinch on a
  // trackpad arrives as ctrl-wheel, so pinch and ctrl/cmd-wheel zoom time.
  svg.addEventListener("wheel", function (e) {
    if (!e.ctrlKey && !e.metaKey && !e.shiftKey) return;
    e.preventDefault();
    if (e.shiftKey) {
      if (isDistribution(S.type)) return;
      var yr = svg.getBoundingClientRect();
      zoomY(Math.exp(e.deltaY * 0.0014), (e.clientY - yr.top) / yr.height);
      return;
    }
    var win = windowMs(), span = win[1] - win[0];
    var r = svg.getBoundingClientRect();
    var frac = Math.max(0, Math.min(1, ((e.clientX - r.left) / r.width * W - PAD_L) / (W - PAD_L)));
    var focus = win[0] + span * frac;
    var next = Math.max(2 * HOUR, Math.min(LAST - FIRST, span * (e.deltaY > 0 ? 1.25 : 0.8)));
    setWin(focus - next * frac, focus - next * frac + next);
  }, { passive: false });

  var drag = null;
  svg.addEventListener("pointerdown", function (e) {
    var measuring = (S.measure || e.metaKey || e.ctrlKey) && view && !isDistribution(S.type);
    drag = { x: e.clientX, y: e.clientY, shift: e.shiftKey, alt: e.altKey, measure: measuring,
      ia: measuring ? idxAt(e.clientX) : 0, win: windowMs(), moved: false, yOffset: S.yOffset, yZoom: S.yZoom };
    if (!measuring && measured) { measured = null; setHidden(q(".ch-meas"), true); }
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener("pointermove", function (e) {
    if (drag && drag.measure) {
      drag.moved = true; setHidden(q(".ch-cross"), true);
      measured = { a: drag.ia, b: idxAt(e.clientX) }; drawMeasure(measured.a, measured.b); return;
    }
    if (measured && !drag) return;
    if (S.type === "histogram" && histView) hoverHistogram(e);
    else if (S.type === "heatmap" && heatView) hoverHeatmap(e);
    else if (view && S.cross) hoverSeries(e);
    if (!drag) return;
    drag.moved = true;
    var r = svg.getBoundingClientRect();
    if (drag.shift) {
      var x1 = Math.min(drag.x, e.clientX) - r.left, x2 = Math.max(drag.x, e.clientX) - r.left;
      var sel = q(".ch-sel"); setHidden(sel, false);
      sel.setAttribute("x", (x1 / r.width * W).toFixed(1));
      sel.setAttribute("width", ((x2 - x1) / r.width * W).toFixed(1));
      sel.setAttribute("y", PAD_T); sel.setAttribute("height", H - PAD_T - PAD_B);
    } else if (drag.alt) {
      if (isDistribution(S.type)) return;
      S.yOffset = drag.yOffset + (e.clientY - drag.y) / r.height * drag.yZoom;
      draw();
    } else if (!isDistribution(S.type) || S.type === "histogram" || S.type === "heatmap") {
      var span = drag.win[1] - drag.win[0];
      var shift = -(e.clientX - drag.x) / (r.width * (W - PAD_L) / W) * span;
      S.win = clampWin(drag.win[0] + shift, drag.win[1] + shift); draw();
    }
  });
  svg.addEventListener("pointerup", function (e) {
    setHidden(q(".ch-sel"), true);
    if (drag && drag.shift && drag.moved && !drag.measure) {
      var r = svg.getBoundingClientRect(), span = drag.win[1] - drag.win[0];
      var f1 = (((Math.min(drag.x, e.clientX) - r.left) / r.width * W) - PAD_L) / (W - PAD_L);
      var f2 = (((Math.max(drag.x, e.clientX) - r.left) / r.width * W) - PAD_L) / (W - PAD_L);
      if (f2 - f1 > 0.01) setWin(drag.win[0] + span * Math.max(0, f1), drag.win[0] + span * Math.min(1, f2));
    }
    drag = null;
  });
  svg.addEventListener("pointerleave", function () {
    if (measured) return;
    setHidden(q(".ch-cross"), true); setHidden(q("[data-tip]"), true);
    root.querySelectorAll(".ch-hbar").forEach(function (bar) { bar.classList.remove("ch-hbar-hot"); });
    if (view) readout(view.n - 1);
  });
  svg.addEventListener("dblclick", function () {
    S.win = null; S.yZoom = 1; S.yOffset = 0; measured = null; setHidden(q("[data-tip]"), true); draw();
  });

  root.addEventListener("keydown", function (e) {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    var win = windowMs(), span = win[1] - win[0], stp = span * 0.15;
    if (e.key === "ArrowLeft" && !e.shiftKey) { e.preventDefault(); step(-1); return; }
    if (e.key === "ArrowRight" && !e.shiftKey) { e.preventDefault(); step(1); return; }
    if (e.key === "ArrowLeft") S.win = clampWin(win[0] - stp, win[1] - stp);
    else if (e.key === "ArrowRight") S.win = clampWin(win[0] + stp, win[1] + stp);
    else if (e.key === "ArrowUp") { e.preventDefault(); panY(0.08); return; }
    else if (e.key === "ArrowDown") { e.preventDefault(); panY(-0.08); return; }
    else if ((e.key === "+" || e.key === "=") && e.shiftKey) { e.preventDefault(); zoomY(0.75); return; }
    else if (e.key === "-" && e.shiftKey) { e.preventDefault(); zoomY(1 / 0.75); return; }
    else if (e.key === "+" || e.key === "=") S.win = clampWin(win[0] + stp, win[1] - stp);
    else if (e.key === "-") S.win = clampWin(win[0] - stp, win[1] + stp);
    else if (e.key.toLowerCase() === "m") { q('[data-act="measure"]').click(); return; }
    else if (e.key === "Escape" && measured) { measured = null; setHidden(q("[data-tip]"), true); }
    else if (e.key.toLowerCase() === "r") { S.win = null; S.yZoom = 1; S.yOffset = 0; measured = null; }
    else return;
    e.preventDefault(); draw();
  });

  // ---- controls -------------------------------------------------------------
  function seg(sel, attr, fn) {
    root.querySelectorAll(sel + " button").forEach(function (b) {
      b.addEventListener("click", function () { if (!b.disabled) fn(b.dataset[attr], b); });
    });
  }
  function exclusive(sel, b) {
    root.querySelectorAll(sel + " button").forEach(function (o) { o.classList.remove("on"); });
    b.classList.add("on");
  }
  function pickRange(key) {
    S.range = key; S.win = null; S.yZoom = 1; S.yOffset = 0; measured = null; draw();
  }
  seg(".ch-ranges", "r", function (v) { pickRange(v); });
  seg(".ch-intervals", "iv", function (v, b) { exclusive(".ch-intervals", b); S.interval = +v; measured = null; draw(); });
  seg(".ch-types", "type", function (v, b) { exclusive(".ch-types", b); S.type = v;
    S.yZoom = 1; S.yOffset = 0; measured = null; setHidden(q("[data-tip]"), true); draw(); });
  seg(".ch-overlays", "ov", function (v, b) { S[v] = !S[v]; b.classList.toggle("on", S[v]); draw(); });
  seg(".ch-days", "days", function (v, b) { exclusive(".ch-days", b); S.days = v; measured = null; draw(); });

  var hFrom = q("[data-hfrom]"), hTo = q("[data-hto]"), opts1 = "", opts2 = "";
  for (var hh = 0; hh < 24; hh++) opts1 += '<option value="' + hh + '">' + ("0" + hh).slice(-2) + ":00</option>";
  for (var hh2 = 1; hh2 <= 24; hh2++) opts2 += '<option value="' + hh2 + '">' + ("0" + hh2).slice(-2) + ":00</option>";
  hFrom.innerHTML = opts1; hTo.innerHTML = opts2; hFrom.value = "0"; hTo.value = "24";
  function hours() { S.hFrom = +hFrom.value; S.hTo = +hTo.value; measured = null; draw(); }
  hFrom.addEventListener("change", hours); hTo.addEventListener("change", hours);

  function applyDates() {
    var f = q("[data-from]").value, t = q("[data-to]").value;
    if (!f || !t) return;
    var a = f.split("-"), b = t.split("-");
    var start = zms(+a[0], +a[1] - 1, +a[2]), end = zms(+b[0], +b[1] - 1, +b[2] + 1) - HALF;
    if (end <= start) { var tmp = start; start = end; end = tmp; }
    S.win = [Math.max(FIRST, start), Math.min(LAST, end)];
    if (S.win[1] - S.win[0] < HOUR) S.win = clampWin(S.win[0], S.win[0] + DAY);
    measured = null; draw();
  }
  root.querySelectorAll("[data-from],[data-to]").forEach(function (inp) {
    inp.addEventListener("keydown", function (e) { if (e.key === "Enter") applyDates(); });
  });

  root.querySelectorAll(".ch-btn").forEach(function (b) {
    b.addEventListener("click", function () {
      if (b.disabled) return;
      var a = b.dataset.act;
      if (a === "reset") { S.win = null; S.yZoom = 1; S.yOffset = 0; measured = null; setHidden(q("[data-tip]"), true); draw(); }
      else if (a === "prev") step(-1);
      else if (a === "next") step(1);
      else if (a === "dates") applyDates();
      else if (a === "measure") { S.measure = !S.measure; b.classList.toggle("on", S.measure);
        b.setAttribute("aria-pressed", String(S.measure)); svg.classList.toggle("ch-measuring", S.measure);
        if (!S.measure) { measured = null; setHidden(q(".ch-meas"), true); setHidden(q("[data-tip]"), true); } }
      else if (a === "zone") { S.utc = !S.utc; b.textContent = S.utc ? "UTC" : "Local"; navPts = null; draw(); }
      else if (a === "grid") { S.grid = !S.grid; b.classList.toggle("on", S.grid);
        b.setAttribute("aria-pressed", String(S.grid)); draw(); }
      else if (a === "cross") { S.cross = !S.cross; b.classList.toggle("on", S.cross);
        b.setAttribute("aria-pressed", String(S.cross)); if (!S.cross) setHidden(q(".ch-cross"), true); }
      else if (a === "log") { S.logY = !S.logY; b.classList.toggle("on", S.logY);
        b.setAttribute("aria-pressed", String(S.logY)); draw(); }
      else if (a === "pctchg") { S.pctChange = !S.pctChange; b.classList.toggle("on", S.pctChange);
        b.setAttribute("aria-pressed", String(S.pctChange)); S.yZoom = 1; S.yOffset = 0; draw(); }
      else if (a === "y-in") zoomY(0.75);
      else if (a === "y-out") zoomY(1 / 0.75);
      else if (a === "csv") {
        var rows, csvName;
        if (S.type === "histogram" && histView) {
          rows = [["bin_start", "bin_end", "count"]];
          histView.edges.forEach(function (e2, i) { rows.push([e2[0], e2[1], histView.counts[i]]); });
          csvName = CFG.key + "_histogram.csv";
        } else if (S.type === "heatmap" && heatView) {
          rows = [["weekday", "hour", "mean", "samples"]];
          heatView.DOWS.forEach(function (dow, r) { for (var c = 0; c < 24; c++) {
            var cell = heatView.cells[r][c]; rows.push([dow, c, cell.n ? cell.mean : "", cell.n]); } });
          csvName = CFG.key + "_heatmap.csv";
        } else if (view) {
          rows = [["interval_start", "open", "high", "low", "close", "mean", "samples"]];
          view.raw.forEach(function (p) { rows.push([new Date(p.t).toISOString(), p.o, p.h, p.l, p.c, p.m, p.n]); });
          csvName = CFG.key + "_" + isoDay(view.win[0]) + "_" + isoDay(view.win[1]) + ".csv";
        } else return;
        var csv = rows.map(function (r) { return r.join(","); }).join(String.fromCharCode(10));
        var el = document.createElement("a");
        el.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
        el.download = csvName; el.click();
        URL.revokeObjectURL(el.href);
      }
      else if (a === "expand") {
        var expanded = !root.classList.contains("ch-full");
        root.classList.toggle("ch-full", expanded);
        document.body.classList.toggle("ch-lock", expanded);
        if (expanded) { root.setAttribute("role", "dialog"); root.setAttribute("aria-modal", "true"); }
        else { root.removeAttribute("role"); root.removeAttribute("aria-modal"); }
        b.setAttribute("aria-expanded", String(expanded));
        b.textContent = expanded ? "Exit full screen" : "Full screen";
        if (expanded) root.querySelector(".ch-full-close").focus(); else root.focus();
        requestAnimationFrame(draw);
      }
    });
  });

  root.querySelector(".ch-full-close").addEventListener("click", function () {
    var button = root.querySelector('[data-act="expand"]');
    root.classList.remove("ch-full"); document.body.classList.remove("ch-lock");
    root.removeAttribute("role"); root.removeAttribute("aria-modal");
    button.setAttribute("aria-expanded", "false"); button.textContent = "Full screen";
    button.focus(); requestAnimationFrame(draw);
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && root.classList.contains("ch-full"))
      root.querySelector(".ch-full-close").click();
    if (e.key === "Tab" && root.classList.contains("ch-full")) {
      var items = Array.from(root.querySelectorAll('button:not([disabled]),input,select,[tabindex]:not([tabindex="-1"])'))
        .filter(function (item) { return item.offsetParent !== null; });
      if (!items.length) return;
      var first = items[0], last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    }
  });

  draw();
})();
