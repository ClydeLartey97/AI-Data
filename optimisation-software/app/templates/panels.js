
// Compact charts: a hover readout, and a larger view with a summary and a table.
(function () {
  var open = null;
  var previousFocus = null;
  var placeholder = null;

  function button(label, tool, title) {
    var b = document.createElement("button");
    b.type = "button"; b.textContent = label; b.dataset.tool = tool;
    if (title) b.title = title;
    return b;
  }

  function cssColor(panel, value) {
    if (!value) return "#4b8cff";
    if (value.slice(0, 2) !== "--") return value;
    return getComputedStyle(panel).getPropertyValue(value).trim() || "#4b8cff";
  }

  function finite(value) { return Number.isFinite(Number(value)); }
  function copyView(v) { return {xmin:v.xmin, xmax:v.xmax, ymin:v.ymin, ymax:v.ymax}; }
  function padded(lo, hi, ratio) {
    var span = hi - lo;
    if (!(span > 0)) span = Math.max(1, Math.abs(lo) * .1);
    return [lo - span * ratio, hi + span * ratio];
  }

  // The opened view of a chart. It answers "what is the value, and when":
  // a readout of every series, lowest/average/highest for the range shown,
  // and the values as a table.
  function numericWorkbench(panel, source, data) {
    var host = document.createElement("div");
    host.className = "pnl-workbench";
    var isBar = data.kind === "bar", isScatter = data.kind === "scatter";
    var hint = isBar ? "" : isScatter
      ? "Click a dot to keep its details on screen. Drag across an area to zoom into it."
      : "Move along the graph to read every value. Drag across a period to see only that period.";
    host.innerHTML = '<div class="pnl-toolbar" role="toolbar" aria-label="Chart controls"></div>' +
      '<div class="pnl-viewport"><canvas tabindex="0"></canvas>' +
      '<div class="pnl-tooltip" role="status" aria-live="polite" hidden></div></div>' +
      '<div class="pnl-summary"></div><div class="pnl-data" hidden></div>';
    panel.appendChild(host);

    var toolbar = host.querySelector(".pnl-toolbar"), note = document.createElement("span");
    note.className = "pnl-hint"; note.textContent = hint; toolbar.appendChild(note);
    if (!isBar) toolbar.appendChild(button("Show all", "fit", "Go back to the full range"));
    toolbar.appendChild(button("Table", "data", "Show every value"));
    toolbar.appendChild(button("CSV", "csv", "Download the values"));
    toolbar.appendChild(button("PNG", "png", "Download the graph as a picture"));

    var canvas = host.querySelector("canvas"), ctx = canvas.getContext("2d");
    var tip = host.querySelector(".pnl-tooltip"), summary = host.querySelector(".pnl-summary");
    var table = host.querySelector(".pnl-data"), fitButton = toolbar.querySelector('[data-tool="fit"]');
    var hidden = new Set(), state = {hover: null, pin: null, drag: null, pointers: new Map(), pinch: null};
    var margin = {l: 70, r: 20, t: 18, b: 52};
    var allSeries = (data.series || []).map(function (s, index) {
      return {name: s.name, color: s.color, dash: s.dash, area: s.area || data.area, radius: s.radius,
        width: s.width, index: index,
        points: (s.points || []).filter(function (p) { return finite(p[0]) && finite(p[1]); })
          .map(function (p) { return [+p[0], +p[1], p[2] || ""]; })};
    });
    function shown() { return allSeries.filter(function (s) { return !hidden.has(s.index) && s.points.length; }); }
    var isTime = data.xTime !== undefined && finite(data.xTime);

    function fmt(v, precision) {
      if (!finite(v)) return "n/a";
      var a = Math.abs(v), d = precision === undefined ? (a < 10 ? 2 : a < 100 ? 1 : 0) : precision;
      if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
      if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
      return Number(v).toLocaleString("en-GB", {maximumFractionDigits: d, minimumFractionDigits: 0});
    }
    function clock(hours, long) {
      return new Date(+data.xTime + hours * 36e5).toLocaleString("en-GB", long
        ? {timeZone: "UTC", weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"}
        : {timeZone: "UTC", weekday: "short", hour: "2-digit", minute: "2-digit"});
    }
    function xText(v) { return isTime ? clock(v, true) + " UTC" : fmt(v, data.xPrecision) + (data.xSuffix || ""); }
    function yText(v) { return fmt(v, data.precision) + (data.ySuffix || ""); }
    function escapeText(value) { var n = document.createElement("span"); n.textContent = String(value); return n.innerHTML; }

    function niceTicks(lo, hi, count) {
      var raw = ((hi - lo) || 1) / count, power = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / power;
      var step = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * power, out = [];
      for (var v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6 && out.length < 20; v += step) out.push(+v.toPrecision(12));
      out.decimals = step >= 1 ? 0 : Math.min(4, -Math.floor(Math.log10(step) + 1e-9));
      return out;
    }
    function timeTicks(lo, hi, count) {
      var origin = +data.xTime / 36e5, steps = [.5, 1, 2, 3, 6, 12, 24, 48, 168], step = 336, out = [];
      for (var i = 0; i < steps.length; i++) if ((hi - lo) / steps[i] <= count) { step = steps[i]; break; }
      for (var v = Math.ceil((origin + lo) / step - 1e-9) * step - origin; v <= hi + 1e-6; v += step) out.push(v);
      return out;
    }

    // Values in view. A line chart keeps the points inside the x range.
    function inView(s) {
      var v = state.view, e = (v.xmax - v.xmin) * 1e-9;
      return s.points.filter(function (p) {
        return p[0] >= v.xmin - e && p[0] <= v.xmax + e && (!isScatter || (p[1] >= v.ymin && p[1] <= v.ymax));
      });
    }
    function fitY() {
      if (isScatter) return;
      var ys = [];
      shown().forEach(function (s) { inView(s).forEach(function (p) { ys.push(p[1]); }); });
      if (data.band && !hidden.has(0)) [data.band.low, data.band.high].forEach(function (line) {
        (line || []).forEach(function (p) {
          if (finite(p[0]) && finite(p[1]) && +p[0] >= state.view.xmin && +p[0] <= state.view.xmax) ys.push(+p[1]);
        });
      });
      if (!ys.length) return;
      if (data.zero || isBar) ys.push(0);
      var r = padded(Math.min.apply(null, ys), Math.max.apply(null, ys), .07);
      if ((data.zero || isBar) && Math.min.apply(null, ys) === 0) r[0] = 0;
      state.view.ymin = r[0]; state.view.ymax = r[1];
    }
    function fit() {
      var xs = [], ys = [];
      shown().forEach(function (s) { s.points.forEach(function (p) { xs.push(p[0]); ys.push(p[1]); }); });
      if (!xs.length) { xs = [0, 1]; ys = [0, 1]; }
      var xlo = Math.min.apply(null, xs), xhi = Math.max.apply(null, xs);
      var xr = isBar ? [-.5, xs.length - .5] : isScatter || !(xhi > xlo) ? padded(xlo, xhi, .03) : [xlo, xhi];
      var yr = padded(Math.min.apply(null, ys), Math.max.apply(null, ys), .06);
      state.view = {xmin: xr[0], xmax: xr[1], ymin: yr[0], ymax: yr[1]};
      fitY(); state.base = copyView(state.view); update();
    }
    function setView(v) {
      // Never zoom out past the data, or in past a few points.
      var b = state.base, span = Math.min(v.xmax - v.xmin, b.xmax - b.xmin);
      span = Math.max(span, (b.xmax - b.xmin) / 400);
      v.xmin = Math.max(b.xmin, Math.min(v.xmin, b.xmax - span)); v.xmax = v.xmin + span;
      if (isScatter) {
        var h = Math.max(Math.min(v.ymax - v.ymin, b.ymax - b.ymin), (b.ymax - b.ymin) / 400);
        v.ymin = Math.max(b.ymin, Math.min(v.ymin, b.ymax - h)); v.ymax = v.ymin + h;
      }
      state.view = v; fitY(); update();
    }
    function zoomed() {
      return !!state.base && ["xmin", "xmax"].concat(isScatter ? ["ymin", "ymax"] : []).some(function (k) {
        return Math.abs(state.view[k] - state.base[k]) > 1e-9 * (Math.abs(state.base[k]) + 1);
      });
    }

    function dims() {
      var w = Math.max(280, canvas.clientWidth), h = Math.max(200, canvas.clientHeight);
      return {w: w, h: h, pw: w - margin.l - margin.r, ph: h - margin.t - margin.b};
    }
    function X(v, d) { return margin.l + (v - state.view.xmin) / ((state.view.xmax - state.view.xmin) || 1) * d.pw; }
    function Y(v, d) { return margin.t + (state.view.ymax - v) / ((state.view.ymax - state.view.ymin) || 1) * d.ph; }
    function invX(px, d) { return state.view.xmin + (px - margin.l) / d.pw * (state.view.xmax - state.view.xmin); }
    function invY(py, d) { return state.view.ymax - (py - margin.t) / d.ph * (state.view.ymax - state.view.ymin); }
    function canvasPoint(event) { var r = canvas.getBoundingClientRect(); return {x: event.clientX - r.left, y: event.clientY - r.top}; }
    function inPlot(p, d) { return p.x >= margin.l - 2 && p.x <= d.w - margin.r + 2 && p.y >= margin.t && p.y <= d.h - margin.b; }

    // What the pointer is on: one x value for lines and bars, one dot for scatter.
    function target(p, d) {
      if (!p || !inPlot(p, d)) return null;
      var best = null;
      shown().forEach(function (s) {
        inView(s).forEach(function (pt) {
          var dx = X(pt[0], d) - p.x, dy = isScatter ? Y(pt[1], d) - p.y : 0, dist = dx * dx + dy * dy;
          if (!best || dist < best.dist) best = {dist: dist, x: pt[0], point: pt, series: s};
        });
      });
      return best && isScatter && best.dist > 900 ? null : best;
    }
    function readout(hit) {
      if (isBar) return [hit.series.name, yText(hit.point[1])].concat(hit.point[2] ? [hit.point[2]] : []);
      if (isScatter) return [hit.point[2] || hit.series.name,
        (data.xLabel || "X") + ": " + xText(hit.point[0]), (data.yLabel || "Y") + ": " + yText(hit.point[1])];
      var lines = [isTime ? xText(hit.x) : (data.xLabel || "X") + " " + xText(hit.x)];
      shown().forEach(function (s) {
        var pt = s.points.find(function (p) { return p[0] === hit.x; });
        if (pt) lines.push(s.name + ": " + yText(pt[1]));
      });
      if (data.band) {
        var at = function (line) { return (line || []).find(function (p) { return +p[0] === hit.x; }); };
        var low = at(data.band.low), high = at(data.band.high);
        if (low && high) lines.push((data.band.name || "Range") + ": " + fmt(+low[1], data.precision) + " to " + yText(+high[1]));
      }
      return lines;
    }

    function draw() {
      var d = dims(), ratio = Math.max(1, window.devicePixelRatio || 1);
      if (canvas.width !== Math.round(d.w * ratio) || canvas.height !== Math.round(d.h * ratio)) {
        canvas.width = Math.round(d.w * ratio); canvas.height = Math.round(d.h * ratio);
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      var text = cssColor(panel, "--text-2"), faint = cssColor(panel, "--text-3"), sep = cssColor(panel, "--sep");
      var font = getComputedStyle(panel).fontFamily;
      ctx.fillStyle = cssColor(panel, "--card"); ctx.fillRect(0, 0, d.w, d.h);
      var yTicks = niceTicks(state.view.ymin, state.view.ymax, 8);
      ctx.strokeStyle = sep; ctx.lineWidth = 1; ctx.fillStyle = text; ctx.font = "12px " + font; ctx.textAlign = "right";
      yTicks.forEach(function (v) {
        var y = Y(v, d); ctx.beginPath(); ctx.moveTo(margin.l, y); ctx.lineTo(d.w - margin.r, y); ctx.stroke();
        ctx.fillText(Number(v).toLocaleString("en-GB", {minimumFractionDigits: yTicks.decimals, maximumFractionDigits: yTicks.decimals}), margin.l - 9, y + 4);
      });

      ctx.textAlign = "center";
      var count = Math.max(2, Math.floor(d.pw / (isTime ? 105 : 70))), axisY = d.h - margin.b + 19;
      if (isBar) allSeries.forEach(function (s) {
        if (!s.points.length) return;
        var room = Math.max(4, Math.floor(d.pw / allSeries.length / 7)), name = s.name;
        ctx.fillText(name.length > room ? name.slice(0, room - 1) + "…" : name, X(s.points[0][0], d), axisY);
      });
      else {
        var xTicks = isTime ? timeTicks(state.view.xmin, state.view.xmax, count) : niceTicks(state.view.xmin, state.view.xmax, count);
        xTicks.forEach(function (v) {
          if (data.xPrecision === 0 && v % 1) return;
          var label = isTime ? clock(v) : fmt(v, Math.max(xTicks.decimals, 0)) + (data.xSuffix || "");
          ctx.fillText(label, Math.min(d.w - 34, X(v, d)), axisY);
        });
      }
      ctx.fillStyle = text;
      if (!isBar) ctx.fillText(isTime ? "Time (UTC)" : data.xLabel || "", margin.l + d.pw / 2, d.h - 9);
      var unit = (data.ySuffix || "").trim();
      ctx.save(); ctx.translate(14, margin.t + d.ph / 2); ctx.rotate(-Math.PI / 2);
      ctx.fillText((data.yLabel || "") + (unit ? " (" + unit + ")" : ""), 0, 0); ctx.restore();

      ctx.save(); ctx.beginPath(); ctx.rect(margin.l - 6, margin.t - 6, d.pw + 12, d.ph + 7); ctx.clip();
      (data.guides || []).forEach(function (g) {
        ctx.strokeStyle = faint; ctx.setLineDash([5, 5]); ctx.beginPath();
        var x = X(+g.value, d), y = Y(+g.value, d);
        if (g.axis === "x") { ctx.moveTo(x, margin.t); ctx.lineTo(x, d.h - margin.b); }
        else { ctx.moveTo(margin.l, y); ctx.lineTo(d.w - margin.r, y); }
        ctx.stroke(); ctx.setLineDash([]);
        if (g.label) {
          ctx.fillStyle = text; ctx.textAlign = "left";
          if (g.axis === "x") ctx.fillText(g.label, x + 6, margin.t + 12); else ctx.fillText(g.label, d.w - margin.r - ctx.measureText(g.label).width - 4, y - 6);
        }
      });
      if (data.band && data.band.low && data.band.high && !hidden.has(0)) {
        ctx.beginPath();
        data.band.high.forEach(function (p, i) { i ? ctx.lineTo(X(+p[0], d), Y(+p[1], d)) : ctx.moveTo(X(+p[0], d), Y(+p[1], d)); });
        data.band.low.slice().reverse().forEach(function (p) { ctx.lineTo(X(+p[0], d), Y(+p[1], d)); });
        ctx.closePath(); ctx.globalAlpha = .14; ctx.fillStyle = cssColor(panel, data.band.color); ctx.fill(); ctx.globalAlpha = 1;
      }
      var hit = state.drag && state.drag.moved ? null : target(state.hover, d) || state.pin;
      shown().forEach(function (s) {
        var colour = cssColor(panel, s.color); ctx.strokeStyle = colour; ctx.fillStyle = colour;
        if (isBar) {
          var w = Math.min(90, d.pw / allSeries.length * .6), p = s.points[0], top = Y(p[1], d);
          ctx.globalAlpha = hit && hit.series !== s ? .45 : .85;
          ctx.fillRect(X(p[0], d) - w / 2, top, w, Math.max(1, Y(0, d) - top)); ctx.globalAlpha = 1;
          ctx.fillStyle = cssColor(panel, "--text"); ctx.textAlign = "center"; ctx.fillText(yText(p[1]), X(p[0], d), top - 7);
        } else if (isScatter) {
          ctx.globalAlpha = .62;
          s.points.forEach(function (p) { ctx.beginPath(); ctx.arc(X(p[0], d), Y(p[1], d), s.radius || 3, 0, Math.PI * 2); ctx.fill(); });
          ctx.globalAlpha = 1;
        } else {
          if (s.area) {
            ctx.beginPath(); ctx.moveTo(X(s.points[0][0], d), d.h - margin.b);
            s.points.forEach(function (p) { ctx.lineTo(X(p[0], d), Y(p[1], d)); });
            ctx.lineTo(X(s.points[s.points.length - 1][0], d), d.h - margin.b); ctx.closePath();
            ctx.globalAlpha = .12; ctx.fill(); ctx.globalAlpha = 1;
          }
          ctx.beginPath(); ctx.lineWidth = s.width || 2; ctx.lineJoin = "round"; ctx.setLineDash(s.dash ? [6, 5] : []);
          s.points.forEach(function (p, i) { i ? ctx.lineTo(X(p[0], d), Y(p[1], d)) : ctx.moveTo(X(p[0], d), Y(p[1], d)); });
          ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
        }
      });

      if (hit && !isBar) {
        var hx = X(hit.x, d);
        if (!isScatter) { ctx.strokeStyle = faint; ctx.beginPath(); ctx.moveTo(hx, margin.t); ctx.lineTo(hx, d.h - margin.b); ctx.stroke(); }
        shown().forEach(function (s) {
          var p = isScatter ? (s === hit.series ? hit.point : null) : s.points.find(function (q) { return q[0] === hit.x; });
          if (!p) return;
          ctx.fillStyle = cssColor(panel, s.color); ctx.strokeStyle = cssColor(panel, "--text"); ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(X(p[0], d), Y(p[1], d), isScatter ? 6 : 4, 0, Math.PI * 2); ctx.fill(); if (isScatter) ctx.stroke();
          ctx.lineWidth = 1;
        });
      }
      if (state.drag && state.drag.moved && !state.drag.pan) {
        var a = state.drag, y0 = isScatter ? Math.min(a.y, a.y1) : margin.t, y1 = isScatter ? Math.max(a.y, a.y1) : d.h - margin.b;
        ctx.fillStyle = cssColor(panel, "--blue"); ctx.globalAlpha = .14;
        ctx.fillRect(Math.min(a.x, a.x1), y0, Math.abs(a.x1 - a.x), y1 - y0); ctx.globalAlpha = 1;
      }
      ctx.restore();

      tip.hidden = !hit;
      if (hit) {
        tip.textContent = readout(hit).join("\n");
        var tx = X(hit.x, d), ty = isScatter || isBar ? Y(hit.point[1], d) - 12 : margin.t + 6;
        tip.style.left = Math.max(4, tx + 14 + tip.offsetWidth > d.w ? tx - tip.offsetWidth - 14 : tx + 14) + "px";
        tip.style.top = Math.max(4, Math.min(d.h - tip.offsetHeight - 4, ty)) + "px";
      }
    }

    function extreme(points, axis, sign) {
      return points.reduce(function (best, p) { return !best || sign * p[axis] < sign * best[axis] ? p : best; }, null);
    }
    function lowerFirst(text) { return text.charAt(0).toLowerCase() + text.slice(1); }
    function renderSummary() {
      var head, rows, caption = "", total = 0;
      if (isBar) {
        allSeries.forEach(function (s) { s.points.forEach(function (p) { total += p[1]; }); });
        head = [data.xLabel || "Name", data.yLabel || "Value", "Share", "Details"];
        rows = allSeries.map(function (s) {
          var p = s.points[0] || [0, 0, ""];
          return {s: s, cells: [yText(p[1]), total ? fmt(p[1] / total * 100, 1) + "%" : "n/a", p[2]]};
        });
      } else if (isScatter) {
        var useX = data.xSummary !== false;
        head = ["", "Dots shown"].concat(useX ? ["Lowest " + lowerFirst(data.xLabel || "X")] : [], "Lowest " + lowerFirst(data.yLabel || "Y"));
        rows = allSeries.filter(function (s) { return s.points.length; }).map(function (s) {
          var pts = inView(s), x = extreme(pts, 0, 1), y = extreme(pts, 1, 1);
          return {s: s, cells: [fmt(pts.length, 0)].concat(
            useX ? [x ? xText(x[0]) + (x[2] ? ", " + x[2] : "") : "none"] : [], y ? yText(y[1]) + (y[2] ? ", " + y[2] : "") : "none")};
        });
      } else {
        head = ["", "Lowest", "Average", "Highest"].concat(data.stepHours ? ["Energy"] : []);
        rows = allSeries.filter(function (s) { return s.points.length; }).map(function (s) {
          var pts = inView(s), lo = extreme(pts, 1, 1), hi = extreme(pts, 1, -1);
          var sum = pts.reduce(function (t, p) { return t + p[1]; }, 0), flat = lo && hi && lo[1] === hi[1];
          function when(p) { return flat ? "" : " at " + (isTime ? clock(p[0]) : xText(p[0])); }
          var cells = pts.length ? [yText(lo[1]) + when(lo), yText(sum / pts.length), yText(hi[1]) + when(hi)] : ["none", "none", "none"];
          if (data.stepHours) cells.push(fmt(sum * data.stepHours, 1) + " kWh");
          return {s: s, cells: cells};
        });
        var from = xText(state.view.xmin), to = xText(state.view.xmax);
        caption = (zoomed() ? "Selected range: " : "Full range: ") + from + " to " + to;
      }
      summary.innerHTML = (caption ? "<p>" + escapeText(caption) + "</p>" : "") + "<div><table><thead><tr>" +
        head.map(function (h) { return "<th>" + escapeText(h) + "</th>"; }).join("") + "</tr></thead><tbody>" +
        rows.map(function (r) {
          var name = '<i style="background:' + escapeText(cssColor(panel, r.s.color)) + '"></i>' + escapeText(r.s.name);
          return "<tr" + (hidden.has(r.s.index) ? ' class="off"' : "") + "><th scope=\"row\">" +
            (isBar || rows.length < 2 ? name : '<button type="button" class="pnl-series" data-series="' + r.s.index +
              '" aria-pressed="' + !hidden.has(r.s.index) + '" title="Show or hide this on the graph">' + name + "</button>") +
            "</th>" + r.cells.map(function (c) { return "<td>" + escapeText(c) + "</td>"; }).join("") + "</tr>";
        }).join("") + "</tbody></table></div>";
    }
    function update() {
      if (fitButton) fitButton.disabled = !zoomed();
      renderSummary(); if (!table.hidden) rebuildTable(); draw();
    }

    // One row per x value with a column per series when they line up,
    // otherwise one row per point.
    function tableRows(view, plain) {
      var list = allSeries.filter(function (s) { return s.points.length; }), first = list[0];
      var wide = first && !isBar && !isScatter && list.every(function (s) {
        return s.points.length === first.points.length && s.points.every(function (p, i) { return p[0] === first.points[i][0]; });
      });
      function xv(v) { return !plain ? xText(v) : isTime ? new Date(+data.xTime + v * 36e5).toISOString() : v; }
      function yv(v) { return plain ? v : yText(v); }
      function keep(s) { return view ? inView(s) : s.points; }
      var unit = plain && data.ySuffix ? " (" + data.ySuffix.trim() + ")" : "", xName = isTime ? "Time (UTC)" : data.xLabel || "x";
      if (wide) return [[xName].concat(list.map(function (s) { return s.name + unit; }))].concat(keep(first).map(function (p) {
        var i = first.points.indexOf(p);
        return [xv(p[0])].concat(list.map(function (s) { return yv(s.points[i][1]); }));
      }));
      var out = [isBar ? [data.xLabel || "Name", (data.yLabel || "Value") + unit, "Details"]
        : ["Group", data.pointLabel || "Details", xName, (data.yLabel || "y") + unit]];
      list.forEach(function (s) { keep(s).forEach(function (p) {
        out.push(isBar ? [s.name, yv(p[1]), p[2]] : [s.name, p[2], xv(p[0]), yv(p[1])]);
      }); });
      return out;
    }
    function rebuildTable() {
      var rows = tableRows(true), body = rows.slice(1, 1001);
      table.innerHTML = '<div class="pnl-data-scroll"><table><thead><tr>' + rows[0].map(function (h) { return "<th>" + escapeText(h) + "</th>"; }).join("") +
        "</tr></thead><tbody>" + body.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + escapeText(c) + "</td>"; }).join("") + "</tr>"; }).join("") +
        "</tbody></table></div>" + (rows.length > 1001 ? "<p>First 1,000 of " + (rows.length - 1) + " rows. The CSV has all of them.</p>" : "");
    }
    function download(name, blob) {
      var a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 0);
    }
    function csv() {
      var content = tableRows(false, true).map(function (row) {
        return row.map(function (v) { return '"' + String(v).replace(/"/g, '""') + '"'; }).join(",");
      }).join("\n");
      download((panel.id || "chart") + ".csv", new Blob([content], {type: "text/csv;charset=utf-8"}));
    }

    toolbar.addEventListener("click", function (event) {
      var b = event.target.closest("button[data-tool]"); if (!b) return;
      if (b.dataset.tool === "fit") { state.pin = null; fit(); }
      else if (b.dataset.tool === "data") {
        table.hidden = !table.hidden; b.classList.toggle("on", !table.hidden); b.setAttribute("aria-pressed", String(!table.hidden));
        if (!table.hidden) rebuildTable();
      } else if (b.dataset.tool === "csv") csv();
      else canvas.toBlob(function (blob) { if (blob) download((panel.id || "chart") + ".png", blob); }, "image/png");
    });
    summary.addEventListener("click", function (event) {
      var b = event.target.closest("[data-series]"); if (!b) return;
      var index = +b.dataset.series;
      if (hidden.has(index)) hidden.delete(index); else if (shown().length > 1) hidden.add(index);
      state.pin = null; fitY(); update();
      var again = summary.querySelector('[data-series="' + index + '"]'); if (again) again.focus();
    });

    function zoomAt(factor, p) {
      var d = dims(), ax = p ? invX(p.x, d) : (state.view.xmin + state.view.xmax) / 2;
      var ay = p ? invY(p.y, d) : (state.view.ymin + state.view.ymax) / 2, v = copyView(state.view);
      v.xmin = ax + (v.xmin - ax) * factor; v.xmax = ax + (v.xmax - ax) * factor;
      if (isScatter) { v.ymin = ay + (v.ymin - ay) * factor; v.ymax = ay + (v.ymax - ay) * factor; }
      setView(v);
    }
    function panFrom(v, fx, fy) {
      v = copyView(v); var sx = (v.xmax - v.xmin) * fx, sy = (v.ymax - v.ymin) * fy;
      v.xmin += sx; v.xmax += sx; v.ymin += sy; v.ymax += sy; setView(v);
    }
    if (!isBar) canvas.addEventListener("wheel", function (event) {
      event.preventDefault(); zoomAt(Math.exp(event.deltaY * .0014), canvasPoint(event));
    }, {passive: false});
    canvas.addEventListener("dblclick", function () { state.pin = null; fit(); });
    canvas.addEventListener("pointerdown", function (event) {
      if (event.button !== 0 || isBar) return;
      var p = canvasPoint(event); if (!inPlot(p, dims())) return;
      canvas.setPointerCapture(event.pointerId); state.pointers.set(event.pointerId, p);
      if (state.pointers.size === 2) {
        var ps = Array.from(state.pointers.values());
        state.pinch = Math.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y) || 1; state.drag = null;
      } else state.drag = {x: p.x, y: p.y, x1: p.x, y1: p.y, moved: false, pan: event.shiftKey, view: copyView(state.view)};
    });
    canvas.addEventListener("pointermove", function (event) {
      var p = canvasPoint(event), d = dims(); state.hover = p;
      if (state.pointers.has(event.pointerId)) state.pointers.set(event.pointerId, p);
      if (state.pinch && state.pointers.size === 2) {
        var ps = Array.from(state.pointers.values()), now = Math.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y) || 1;
        zoomAt(state.pinch / now, {x: (ps[0].x + ps[1].x) / 2, y: (ps[0].y + ps[1].y) / 2}); state.pinch = now; return;
      }
      if (state.drag) {
        var g = state.drag; g.x1 = Math.max(margin.l, Math.min(d.w - margin.r, p.x)); g.y1 = Math.max(margin.t, Math.min(d.h - margin.b, p.y));
        g.moved = g.moved || Math.abs(p.x - g.x) > 6 || Math.abs(p.y - g.y) > 6;
        if (g.pan && g.moved) return panFrom(g.view, (g.x - p.x) / d.pw, (p.y - g.y) / d.ph);
      }
      draw();
    });
    function pointerUp(event) {
      var g = state.drag, d = dims(); state.pointers.delete(event.pointerId); state.pinch = null; state.drag = null;
      if (event.type === "pointercancel") { state.hover = null; return draw(); }
      if (g && !g.moved) { state.pin = target(canvasPoint(event), d); return draw(); }
      if (g && !g.pan && Math.abs(g.x1 - g.x) > 8 && (!isScatter || Math.abs(g.y1 - g.y) > 8)) {
        state.pin = null;
        return setView({xmin: invX(Math.min(g.x, g.x1), d), xmax: invX(Math.max(g.x, g.x1), d),
          ymin: invY(Math.max(g.y, g.y1), d), ymax: invY(Math.min(g.y, g.y1), d)});
      }
      draw();
    }
    canvas.addEventListener("pointerup", pointerUp); canvas.addEventListener("pointercancel", pointerUp);
    canvas.addEventListener("pointerleave", function () { if (!state.drag) { state.hover = null; draw(); } });
    canvas.addEventListener("keydown", function (event) {
      if (isBar) return;
      var key = event.key, handled = true;
      if (key === "ArrowLeft") panFrom(state.view, -.1, 0); else if (key === "ArrowRight") panFrom(state.view, .1, 0);
      else if (key === "ArrowUp" && isScatter) panFrom(state.view, 0, .1); else if (key === "ArrowDown" && isScatter) panFrom(state.view, 0, -.1);
      else if (key === "+" || key === "=") zoomAt(.75); else if (key === "-") zoomAt(1 / .75); else handled = false;
      if (handled) event.preventDefault();
    });

    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", (source.getAttribute("aria-label") || "Chart") + ". The values are in the table below.");
    fit();
    var observer = new ResizeObserver(draw); observer.observe(host.querySelector(".pnl-viewport"));
    return {focus: function () { canvas.focus({preventScroll: true}); }, destroy: function () { observer.disconnect(); host.remove(); }};
  }

  function mount(panel) {
    var source = panel.querySelector("svg[data-inspector]"); if (!source) return null;
    var raw = source.dataset.inspector, data; try { data = JSON.parse(raw); } catch (error) { return null; }
    if (panel.__workbench && panel.__inspectorRaw === raw) return panel.__workbench;
    if (panel.__workbench) panel.__workbench.destroy();
    panel.__inspectorRaw = raw;
    panel.__workbench = numericWorkbench(panel, source, data);
    return panel.__workbench;
  }

  function closePanel() {
    if(!open)return;var closing=open;closing.classList.remove("pnl-open");closing.removeAttribute("role");closing.removeAttribute("aria-modal");
    var expand=closing.querySelector(".pnl-expand-hint");if(expand)expand.setAttribute("aria-expanded","false");
    if(placeholder&&placeholder.parentNode){placeholder.parentNode.insertBefore(closing,placeholder);placeholder.remove();}
    else closing.remove();placeholder=null;document.body.classList.remove("pnl-lock");open=null;
    if(previousFocus&&previousFocus.focus&&document.contains(previousFocus))previousFocus.focus();
  }
  function openPanel(panel) {
    if(panel===open)return;closePanel();previousFocus=document.activeElement;open=panel;
    placeholder=document.createComment("expanded analytical panel");panel.parentNode.insertBefore(placeholder,panel);document.body.appendChild(panel);
    panel.classList.add("pnl-open");panel.setAttribute("role","dialog");panel.setAttribute("aria-modal","true");
    var expand=panel.querySelector(".pnl-expand-hint");if(expand)expand.setAttribute("aria-expanded","true");document.body.classList.add("pnl-lock");
    var workbench=mount(panel);requestAnimationFrame(function(){if(workbench)workbench.focus();else panel.querySelector(".pnl-close").focus();});
  }


  // Hover readout on the compact chart, like the main time-series chart:
  // a guide line, a dot on each series and every value at that point.
  // Charts drawn by page scripts replace their SVG contents and data, so
  // both are read again on each move.
  function compactValue(v, precision) {
    if (!finite(v)) return "n/a";
    var a = Math.abs(v), d = precision === undefined ? (a < 10 ? 2 : a < 100 ? 1 : 0) : precision;
    if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
    return Number(v).toLocaleString("en-GB", {maximumFractionDigits: d, minimumFractionDigits: 0});
  }
  function attachHover(panel) {
    var tip = document.createElement("div");
    tip.className = "p-tip"; tip.hidden = true; tip.setAttribute("aria-hidden", "true");
    panel.appendChild(tip);
    var cache = {raw: null, data: null};
    var SVGNS = "http://www.w3.org/2000/svg";

    function source() { return panel.querySelector(":scope > svg[data-inspector], svg[data-inspector]"); }
    function dataFor(svg) {
      var raw = svg.dataset.inspector;
      if (raw !== cache.raw) {
        cache.raw = raw;
        try { cache.data = JSON.parse(raw); } catch (error) { cache.data = null; }
      }
      return cache.data;
    }
    function layer(svg) {
      var g = svg.querySelector(".p-hover");
      if (!g) { g = document.createElementNS(SVGNS, "g"); g.setAttribute("class", "p-hover"); svg.appendChild(g); }
      return g;
    }
    function clear() {
      tip.hidden = true;
      var svg = source(), g = svg && svg.querySelector(".p-hover");
      if (g) g.remove();
    }
    function toSvg(svg, event) {
      var matrix = svg.getScreenCTM();
      if (!matrix) return null;
      var pt = svg.createSVGPoint(); pt.x = event.clientX; pt.y = event.clientY;
      return pt.matrixTransform(matrix.inverse());
    }
    function mapper(plot, count) {
      return {
        x: function (value, index) {
          var t = plot.byIndex ? index / Math.max(count - 1, 1)
            : (value - plot.xmin) / ((plot.xmax - plot.xmin) || 1);
          return plot.left + (plot.right - plot.left) * t;
        },
        y: function (value) {
          return plot.top + (plot.bottom - plot.top) * (1 - (value - plot.ymin) / ((plot.ymax - plot.ymin) || 1));
        }
      };
    }
    function row(label, value, color) {
      var dot = color ? '<i style="background:' + color + '"></i>' : "";
      return "<em>" + dot + escapeHtml(label) + "</em><span>" + escapeHtml(value) + "</span>";
    }
    function escapeHtml(value) {
      return String(value).replace(/[&<>"]/g, function (c) {
        return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c];
      });
    }
    function mark(g, x, y, color, r) {
      var c = document.createElementNS(SVGNS, "circle");
      c.setAttribute("cx", x.toFixed(1)); c.setAttribute("cy", y.toFixed(1));
      c.setAttribute("r", r || 3.2); c.setAttribute("class", "p-hover-dot");
      c.style.fill = color; g.appendChild(c);
    }

    function move(event) {
      if (panel.classList.contains("pnl-open")) return clear();
      var svg = source(); if (!svg) return;
      var data = dataFor(svg);
      if (!data || !data.plot || !(data.series || []).length) return clear();
      var p = toSvg(svg, event), plot = data.plot;
      if (!p || p.x < plot.left - 4 || p.x > plot.right + 4) return clear();
      var g = layer(svg); g.innerHTML = "";
      var html = "", anchorX = 0, anchorY = 0;

      if (data.kind === "scatter" || data.kind === "bar") {
        var best = null, bar = data.kind === "bar";
        data.series.forEach(function (series) {
          var m = mapper(plot, (series.points || []).length);
          (series.points || []).forEach(function (pt, i) {
            if (!finite(pt[0]) || !finite(pt[1])) return;
            var sx = m.x(+pt[0], i), sy = m.y(+pt[1]);
            var dist = Math.pow(sx - p.x, 2) + (bar ? 0 : Math.pow(sy - p.y, 2));
            if (!best || dist < best.dist) best = {dist: dist, sx: sx, sy: sy, pt: pt, series: series};
          });
        });
        if (!best || (!bar && best.dist > 900)) return clear();
        var colour = cssColor(panel, best.series.color);
        mark(g, best.sx, best.sy, colour, 4);
        anchorX = best.sx; anchorY = best.sy;
        html = "<b>" + escapeHtml(bar ? best.series.name : best.pt[2] || best.series.name) + "</b>" +
          (bar ? "" : row(data.xLabel || "X", compactValue(+best.pt[0], data.xPrecision) + (data.xSuffix || ""))) +
          row(data.yLabel || "Y", compactValue(+best.pt[1], data.precision) + (data.ySuffix || ""));
      } else {
        var first = data.series[0].points || [], m0 = mapper(plot, first.length), index = 0, gap = Infinity;
        first.forEach(function (pt, i) {
          var d = Math.abs(m0.x(+pt[0], i) - p.x);
          if (d < gap) { gap = d; index = i; }
        });
        if (!first.length) return clear();
        var sx = m0.x(+first[index][0], index);
        var guide = document.createElementNS(SVGNS, "line");
        guide.setAttribute("class", "p-hover-line");
        guide.setAttribute("x1", sx.toFixed(1)); guide.setAttribute("x2", sx.toFixed(1));
        guide.setAttribute("y1", plot.top); guide.setAttribute("y2", plot.bottom);
        g.appendChild(guide);
        html = "<b>" + escapeHtml(first[index][2] || (data.xLabel || "X") + " " +
          compactValue(+first[index][0], data.xPrecision) + (data.xSuffix || "")) + "</b>";
        anchorX = sx; anchorY = plot.bottom;
        data.series.forEach(function (series) {
          var pt = (series.points || [])[index];
          if (!pt || !finite(pt[1])) return;
          var colour = cssColor(panel, series.color), y = mapper(plot, series.points.length).y(+pt[1]);
          mark(g, sx, y, colour);
          anchorY = Math.min(anchorY, y);
          html += row(series.name, compactValue(+pt[1], data.precision) + (data.ySuffix || ""), colour);
        });
        if (data.band && data.band.low && data.band.high && data.band.low[index] && data.band.high[index]) {
          html += row(data.band.name || "Range",
            compactValue(+data.band.low[index][1], data.precision) + " to " +
            compactValue(+data.band.high[index][1], data.precision) + (data.ySuffix || ""));
        }
      }

      tip.innerHTML = html; tip.hidden = false;
      var box = svg.getBoundingClientRect(), host = panel.getBoundingClientRect();
      var matrix = svg.getScreenCTM(), pt = svg.createSVGPoint(); pt.x = anchorX; pt.y = anchorY;
      var screen = pt.matrixTransform(matrix);
      // Beside the guide line at the top of the plot, so the line and the
      // points under the pointer stay visible.
      var plotTop = svg.createSVGPoint(); plotTop.x = anchorX; plotTop.y = plot.top;
      var topScreen = plotTop.matrixTransform(matrix);
      var left = screen.x - host.left + 14, top = topScreen.y - host.top + 2;
      if (left + tip.offsetWidth > host.width - 6) left = screen.x - host.left - tip.offsetWidth - 14;
      if (data.kind !== "line") top = Math.max(box.top - host.top, screen.y - host.top - tip.offsetHeight - 12);
      tip.style.left = Math.max(4, left) + "px"; tip.style.top = Math.max(4, top) + "px";
    }
    panel.addEventListener("pointermove", function (event) {
      if (event.target.closest && event.target.closest(".pnl-expand-hint")) return clear();
      if (!event.target.closest || !event.target.closest("svg")) return clear();
      move(event);
    });
    panel.addEventListener("pointerleave", clear);
  }

  document.querySelectorAll(".pnl").forEach(function(panel,index){var heading=panel.querySelector("h3, h2"),title=heading?heading.textContent.trim():"analytical chart "+(index+1);
    panel.id=panel.id||"analytical-panel-"+(index+1);if(heading){heading.id=heading.id||panel.id+"-title";panel.setAttribute("aria-labelledby",heading.id);}
    var hint=button("Open","expand");hint.className="pnl-expand-hint";hint.setAttribute("aria-label","Open "+title);hint.setAttribute("aria-haspopup","dialog");hint.setAttribute("aria-controls",panel.id);hint.setAttribute("aria-expanded","false");panel.appendChild(hint);
    var close=button("Close","close");close.className="pnl-close";close.setAttribute("aria-label","Close expanded chart");close.addEventListener("click",function(e){e.stopPropagation();closePanel();});panel.appendChild(close);
    hint.addEventListener("click",function(e){e.stopPropagation();openPanel(panel);});panel.addEventListener("click",function(e){if(panel.classList.contains("pnl-open"))return;
      if(e.target.closest&&e.target.closest("button,a,input,select,textarea"))return;openPanel(panel);});
    attachHover(panel);
    panel.addEventListener("inspector:update",function(){if(panel===open)mount(panel);});
  });
  document.addEventListener("keydown",function(event){if(event.key === "Escape"&&open){event.preventDefault();closePanel();return;}
    if(event.key === "Tab"&&open){var focusable=Array.from(open.querySelectorAll('button:not([disabled]),[href],input,select,textarea,[tabindex]:not([tabindex="-1"])')).filter(function(el){return el.offsetParent!==null;});
      if(!focusable.length)return;var first=focusable[0],last=focusable[focusable.length-1];if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}
      else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}}});
})();
