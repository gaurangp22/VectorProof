/* VectorProof results explorer. Plain JS + SVG; data from data.js (window.VP_DATA). */
(() => {
  "use strict";
  const D = window.VP_DATA;
  const $ = (s) => document.querySelector(s);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const S = (i) => `var(--s${i})`;
  const pct = (v, d = 1) => (v == null ? "–" : (100 * v).toFixed(d) + "%");
  const fx = (v, d = 3) => (v == null ? "–" : (+v).toFixed(d));
  const NS = "http://www.w3.org/2000/svg";
  const tip = $("#tip");

  // ---------------------------------------------------------------- charts
  function el(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function scale(type, [d0, d1], [r0, r1]) {
    if (type === "log") {
      const a = Math.log10(d0), b = Math.log10(d1);
      return (v) => r0 + ((Math.log10(v) - a) / (b - a)) * (r1 - r0);
    }
    return (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  }
  function ticks(type, [d0, d1], n = 5) {
    if (type === "log") {
      const out = [];
      for (let e = Math.floor(Math.log10(d0)); e <= Math.ceil(Math.log10(d1)); e++)
        for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= d0 * 0.999 && v <= d1 * 1.001) out.push(v); }
      return out.length > 8 ? out.filter((v) => /^1/.test(String(v))) : out;
    }
    const step0 = (d1 - d0) / n, mag = 10 ** Math.floor(Math.log10(step0));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
    const out = [];
    for (let v = Math.ceil(d0 / step) * step; v <= d1 + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const fmtTick = (v) => (Math.abs(v) >= 1000 ? (v / 1000) + "k" : Math.abs(v) < 0.001 && v !== 0 ? v.toExponential(0) : String(+v.toPrecision(3)));

  function showTip(evt, html) {
    tip.innerHTML = html; tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let x = evt.clientX + 14, y = evt.clientY - h - 10;
    if (x + w > innerWidth - 8) x = evt.clientX - w - 14;
    if (y < 8) y = evt.clientY + 16;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  const hideTip = () => (tip.hidden = true);

  /* opts: {x:{type,domain,label,fmt}, y:{...}, series:[{name,color,points:[{x,y,tip}],line,dash,marker,size,opacity}],
            hline:[values], legend:true} */
  function plot(container, opts) {
    container.innerHTML = "";
    const W = container.clientWidth || 560, H = container.clientHeight || 300;
    const m = { l: 56, r: 14, t: 10, b: opts.legend === false ? 40 : 40 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "chart" }, container);
    const xs = scale(opts.x.type, opts.x.domain, [m.l, W - m.r]);
    const ys = scale(opts.y.type, opts.y.domain, [H - m.b, m.t]);
    const g = el("g", { class: "axis" }, svg);
    for (const t of ticks(opts.y.type, opts.y.domain)) {
      const y = ys(t);
      el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, class: "gridl" }, g);
      el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end" }, g).textContent = (opts.y.fmt || fmtTick)(t);
    }
    for (const t of ticks(opts.x.type, opts.x.domain, 6)) {
      const x = xs(t);
      el("line", { x1: x, x2: x, y1: m.t, y2: H - m.b, class: "gridl" }, g);
      el("text", { x, y: H - m.b + 15, "text-anchor": "middle" }, g).textContent = (opts.x.fmt || fmtTick)(t);
    }
    el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, g).textContent = opts.x.label || "";
    const yl = el("text", { x: 0, y: 0, "text-anchor": "middle", transform: `translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)` }, g);
    yl.textContent = opts.y.label || "";
    for (const v of opts.hline || []) el("line", { x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v), class: "zero" }, svg);
    const clipY = (v) => Math.max(opts.y.domain[0], Math.min(opts.y.domain[1], v));
    const hits = [];
    for (const s of opts.series) {
      const pts = s.points.filter((p) => p.y != null && p.x != null && (opts.y.type !== "log" || p.y > 0) && (opts.x.type !== "log" || p.x > 0));
      if (s.line && pts.length > 1) {
        el("path", { d: "M" + pts.map((p) => `${xs(p.x).toFixed(1)},${ys(clipY(p.y)).toFixed(1)}`).join("L"), fill: "none",
          stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "", "stroke-linejoin": "round" }, svg);
      }
      if (s.marker !== false) {
        for (const p of pts) {
          if (p.y < opts.y.domain[0] || p.y > opts.y.domain[1]) continue;
          const c = el("circle", { cx: xs(p.x), cy: ys(p.y), r: s.size || 4, fill: s.color, "fill-opacity": s.opacity ?? 1,
            stroke: css("--surface"), "stroke-width": 1.5 }, svg);
          hits.push({ x: xs(p.x), y: ys(p.y), p, s, c });
        }
      }
    }
    // nearest-point hover with a hit radius larger than the marks
    const overlay = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    let active = null;
    overlay.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect(), k = W / r.width;
      const mx = (e.clientX - r.left) * k, my = (e.clientY - r.top) * k;
      let best = null, bd = 18 * 18;
      for (const h of hits) { const d = (h.x - mx) ** 2 + (h.y - my) ** 2; if (d < bd) { bd = d; best = h; } }
      if (active && active !== best) active.c.setAttribute("r", active.s.size || 4);
      active = best;
      if (!best) return hideTip();
      best.c.setAttribute("r", (best.s.size || 4) + 2.5);
      showTip(e, `<b>${best.s.name}</b><br>${best.p.tip || `${fx(best.p.x)} , ${fx(best.p.y)}`}`);
    });
    overlay.addEventListener("mouseleave", () => { hideTip(); if (active) active.c.setAttribute("r", active.s.size || 4); active = null; });
    if (opts.legend !== false) {
      const lg = document.createElement("div");
      lg.className = "legend";
      for (const s of opts.series.filter((s) => s.name && !s.nolegend))
        lg.insertAdjacentHTML("beforeend", `<span><i class="swatch" style="background:${s.color}"></i>${s.name}</span>`);
      container.after(lg);
      container._legend?.remove(); container._legend = lg;
    }
  }

  /* grouped bars: groups:[label], series:[{name,color,values:[v], tips:[...]}] */
  function bars(container, { groups, series, y, hline }) {
    container.innerHTML = "";
    const W = container.clientWidth || 560, H = container.clientHeight || 300, m = { l: 48, r: 10, t: 10, b: 34 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": y.label }, container);
    const ys = scale("linear", y.domain, [H - m.b, m.t]);
    for (const t of ticks("linear", y.domain)) {
      el("line", { x1: m.l, x2: W - m.r, y1: ys(t), y2: ys(t), class: "gridl" }, svg);
      el("text", { x: m.l - 6, y: ys(t) + 4, "text-anchor": "end" }, svg).textContent = fmtTick(t);
    }
    const gw = (W - m.l - m.r) / groups.length, bw = Math.min(26, (gw * 0.8) / series.length);
    groups.forEach((gname, i) => {
      const x0 = m.l + i * gw + (gw - bw * series.length) / 2;
      el("text", { x: m.l + (i + 0.5) * gw, y: H - m.b + 16, "text-anchor": "middle" }, svg).textContent = gname;
      series.forEach((s, j) => {
        const v = s.values[i]; if (v == null) return;
        const x = x0 + j * bw + 1, y0 = ys(Math.max(y.domain[0], 0)), y1 = ys(v);
        const h = Math.abs(y0 - y1), r = Math.min(4, h / 2, (bw - 2) / 2);
        // rounded data-end, square baseline
        const top = Math.min(y0, y1);
        const p = el("path", { d: `M${x},${y0}V${top + r}Q${x},${top} ${x + r},${top}H${x + bw - 2 - r}Q${x + bw - 2},${top} ${x + bw - 2},${top + r}V${y0}Z`, fill: s.color }, svg);
        const hit = el("rect", { x: x - 1, y: m.t, width: bw, height: H - m.t - m.b, fill: "transparent" }, svg);
        hit.addEventListener("mousemove", (e) => { p.setAttribute("opacity", 0.8); showTip(e, `<b>${s.name}</b><br>${gname}: ${s.tips ? s.tips[i] : fx(v)}`); });
        hit.addEventListener("mouseleave", () => { p.setAttribute("opacity", 1); hideTip(); });
      });
    });
    for (const v of hline || []) el("line", { x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v), class: "zero" }, svg);
    el("text", { x: 0, y: 0, "text-anchor": "middle", transform: `translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)` }, svg).textContent = y.label;
    const lg = document.createElement("div"); lg.className = "legend";
    for (const s of series) lg.insertAdjacentHTML("beforeend", `<span><i class="swatch" style="background:${s.color}"></i>${s.name}</span>`);
    container.after(lg); container._legend?.remove(); container._legend = lg;
  }

  const tile = (v, k) => `<div class="tile"><div class="v">${v}</div><div class="k">${k}</div></div>`;
  const table = (cols, rows) => `<table><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const empty = (node, msg = "Not available for this dataset yet.") => { node.innerHTML = `<div class="empty">${msg}</div>`; node._legend?.remove(); };

  // ---------------------------------------------------------------- state
  let ds = Object.keys(D.datasets)[0];
  const cur = () => D.datasets[ds];
  const dsel = $("#dataset");
  for (const [k, v] of Object.entries(D.datasets)) dsel.add(new Option(v.label, k));
  dsel.addEventListener("change", () => { ds = dsel.value; render(); });

  let tab = "overview";
  document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => {
    tab = b.dataset.tab;
    document.querySelectorAll("#tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
    document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== tab));
    render();
  }));

  // ---------------------------------------------------------------- views
  function overview() {
    const t = cur().tails, p = cur().policies;
    const h = t?.find((x) => x.index.startsWith("HNSW"));
    const r64 = h?.rows.find((r) => r.budget === 64);
    let best = null;
    if (p) for (const r of p.rows) if (r[0] === "resume" && r[1] === "combined" && r[10] === r[11] && (!best || r[9] > best[9])) best = r;
    $("#tiles").innerHTML = [
      r64 ? tile(fx(r64.mean), "HNSW mean recall@10 at ef = 64") : "",
      r64 ? tile(pct(r64.fail), "of queries still miss &gt; 2 of 10 neighbours") : "",
      best ? tile(pct(best[7]), `failure rate with resumable escalation (fixed: ${pct(best[7] + best[9])})`) : "",
      p ? tile(String(p.rows.filter((r) => r[0] === "restart" && r[1] !== "oracle" && r[10] === r[11]).length),
               `of ${p.rows.filter((r) => r[0] === "restart" && r[1] !== "oracle").length} restart settings beat fixed search in all 5 splits`) : "",
    ].join("");
  }

  function tails() {
    const T = cur().tails;
    if (!T) { ["#t-hist", "#t-curve"].forEach((s) => empty($(s))); $("#t-tiles").innerHTML = ""; return; }
    const isel = $("#t-index");
    if (isel.dataset.ds !== ds) { isel.innerHTML = ""; T.forEach((x, i) => isel.add(new Option(x.index, i))); isel.dataset.ds = ds; isel.value = 0; }
    const ix = T[+isel.value || 0];
    const sl = $("#t-budget");
    const key = ds + "|" + isel.value;
    sl.max = ix.rows.length - 1;
    if (sl.dataset.key !== key) { sl.value = Math.min(5, ix.rows.length - 1); sl.dataset.key = key; }
    const r = ix.rows[+sl.value];
    $("#t-budget-out").textContent = `${ix.budget_name} = ${r.budget}`;
    const tau = +$("#t-tau").value; $("#t-tau-out").textContent = (tau / 10).toFixed(1);
    const tot = r.hist ? r.hist.reduce((a, b) => a + b, 0) : 0;
    const below = r.hist ? r.hist.slice(0, tau).reduce((a, b) => a + b, 0) / tot : null;
    $("#t-tiles").innerHTML = tile(fx(r.mean), "mean recall@10") + tile(fx(r.p5, 1), "5th percentile") +
      tile(pct(below, 2), `P(recall &lt; ${(tau / 10).toFixed(1)})`) + tile(r.hist ? r.hist[0].toLocaleString() : "–", "queries with recall 0") +
      tile(Math.round(r.ndis).toLocaleString(), "distance computations / query") + tile(r.lat50 != null ? `${fx(r.lat50, 2)} / ${fx(r.lat99, 2)}` : "–", "latency p50 / p99 (ms)");
    if (r.hist) {
      bars($("#t-hist"), { groups: r.hist.map((_, i) => (i / 10).toFixed(1)),
        series: [{ name: "queries", color: S(1), values: r.hist.map((c, i) => (i < tau ? c : null)), tips: r.hist.map((c) => `${c.toLocaleString()} queries (${pct(c / tot, 2)})`) },
                 { name: `recall ≥ ${(tau / 10).toFixed(1)}`, color: "var(--rule)", values: r.hist.map((c, i) => (i >= tau ? c : null)), tips: r.hist.map((c) => `${c.toLocaleString()} queries (${pct(c / tot, 2)})`) }],
        y: { domain: [0, Math.max(...r.hist) * 1.08], label: "queries" } });
    } else empty($("#t-hist"));
    const allN = T.flatMap((x) => x.rows.map((q) => q.ndis));
    plot($("#t-curve"), {
      x: { type: "log", domain: [Math.min(...allN) * 0.8, Math.max(...allN) * 1.2], label: "distance computations per query" },
      y: { type: "log", domain: [5e-5, 1], label: "P(recall@10 < 0.8)" },
      series: T.map((x, i) => ({ name: x.index, color: S([1, 2, 7][i]), line: true, dash: i === 2 ? "4 3" : "",
        points: x.rows.map((q) => ({ x: q.ndis, y: q.fail, tip: `${x.budget_name} = ${q.budget}<br>mean ${fx(q.mean)} · fail ${pct(q.fail, 2)}<br>${Math.round(q.ndis).toLocaleString()} distance comps` })) }))
        .concat([{ name: "selected", color: css("--text"), size: 6, nolegend: true, points: [{ x: r.ndis, y: r.fail, tip: `${ix.budget_name} = ${r.budget}` }] }]),
    });
    $("#t-table").innerHTML = table([ix.budget_name, "mean", "p5", "p1", "P(<0.8)", "P(<0.5)", "dist. comps", "p50 ms", "p99 ms"],
      ix.rows.map((q) => [q.budget, fx(q.mean), fx(q.p5, 1), fx(q.p1, 1), pct(q.fail, 2), pct(q.fail5, 2), Math.round(q.ndis).toLocaleString(), fx(q.lat50, 2), fx(q.lat99, 2)]));
  }

  const SIG = { instability: ["instability(ef0,2ef0)", "instability (2nd search)", 7], lid_hat: ["lid_hat", "LID estimate (free)", 1],
    boundary: ["boundary", "boundary (free)", 3], gt: ["GT:lid", "true LID (reference)", 0], contrast: ["contrast", "contrast (free)", 4], short: ["short_walk", "short walk (free)", 2] };
  function hardness() {
    const L = cur().lid;
    if (!L) empty($("#h-lid"));
    else plot($("#h-lid"), {
      x: { type: "linear", domain: [0.5, 10.5], label: "LID decile (10 = hardest)", fmt: (v) => v },
      y: { type: "linear", domain: [0, 0.7], label: "share of failing queries", fmt: (v) => Math.round(v * 100) + "%" },
      hline: [0.1],
      series: Object.entries(L).map(([ef, rows], i) => ({ name: `ef = ${ef}`, color: S([1, 2, 3][i]), line: true,
        points: rows.map((r, j) => ({ x: j + 1, y: r[0], tip: `decile ${j + 1}: ${pct(r[0])} of failures<br>mean recall ${fx(r[1])}` })) })),
    });
    const A = cur().auroc;
    if (!A) return empty($("#h-auroc"));
    const ef0 = +$("#h-ef0").value;
    const dsets = [...new Set(A.map((a) => a.dataset))];
    bars($("#h-auroc"), { groups: dsets, hline: [0.5], y: { domain: [0, 1], label: "AUROC" },
      series: Object.values(SIG).map(([key, name, c]) => ({ name, color: c ? S(c) : "var(--text-2)",
        values: dsets.map((d) => A.find((a) => a.dataset === d && a.ef0 === ef0 && a.signal === key)?.auroc ?? null) })) });
  }

  const PSIG = [["oracle", "oracle (uses ground truth)", 6], ["lid_hat", "LID estimate", 1], ["combined", "combined (logistic)", 7],
    ["boundary", "boundary", 3], ["contrast", "contrast", 4], ["short_walk", "short walk", 5], ["random", "random (control)", 2]];
  function resume() {
    const P = cur().policies;
    if (!P) { empty($("#r-chart")); $("#r-tiles").innerHTML = ""; return; }
    const fs = $("#r-signals");
    if (!fs.dataset.init) {
      for (const [k, n, c] of PSIG)
        fs.insertAdjacentHTML("beforeend", `<label><input type="checkbox" value="${k}" ${["oracle", "lid_hat", "random"].includes(k) ? "checked" : ""}><i class="swatch" style="background:${S(c)}"></i>${n}</label>`);
      fs.addEventListener("change", render); fs.dataset.init = 1;
    }
    const on = new Set([...fs.querySelectorAll("input:checked")].map((i) => i.value));
    const mode = $("#r-mode").value, met = $("#r-metric").value, col = met === "gm" ? 8 : 9, k = met === "gm" ? 1 : 100;
    const rows = P.rows.filter((r) => r[0] === mode);
    const robust = (s) => { const x = rows.filter((r) => r[1] === s); return x.length ? x.filter((r) => r[10] === r[11]).length / x.length : 0; };
    $("#r-tiles").innerHTML = PSIG.filter(([s]) => ["lid_hat", "combined", "random", "oracle"].includes(s))
      .map(([s, n]) => tile(pct(robust(s), 0), `${n}: settings winning in all 5 splits`)).join("");
    const ys = rows.filter((r) => on.has(r[1])).map((r) => r[col] * k);
    const lo = Math.max(met === "gm" ? -0.12 : -20, Math.min(...ys, 0)), hi = Math.max(...ys, 0) * 1.15 + (met === "gm" ? 0.005 : 0.5);
    plot($("#r-chart"), {
      x: { type: "log", domain: [350, 3200], label: "mean distance computations per query" },
      y: { type: "linear", domain: [lo, hi], label: met === "gm" ? "mean recall gain vs fixed" : "failure-rate reduction (pp)" },
      hline: [0],
      series: PSIG.filter(([s]) => on.has(s)).map(([s, n, c]) => ({ name: n, color: S(c), size: 3.2, opacity: 0.75,
        points: rows.filter((r) => r[1] === s).map((r) => ({ x: r[5], y: r[col] * k,
          tip: `ef₀ ${r[2]} → ef₁ ${r[3]}, escalate ${pct(r[4], 0)}<br>recall ${fx(r[6], 4)} · fail ${pct(r[7])}<br>gain ${met === "gm" ? fx(r[8], 4) : (100 * r[9]).toFixed(2) + " pp"} · wins in ${r[10]}/${r[11]} splits` })) })),
    });
  }

  function monotone() {
    const M = cur().monotone;
    if (!M) { empty($("#m-prefix")); empty($("#m-variants")); return; }
    const pr = (M.prefix || []).filter((r) => r.check === "resume_vs_fresh");
    $("#m-prefix").innerHTML = pr.length ? table(["dataset", "ef₀ → ef₁", "identical results", "identical cost", "restart cost avoided"],
      pr.map((r) => [r.dataset, `${r.ef0} → ${r.ef1}`, pct(r.frac_identical_ids, 1), pct(r.frac_identical_cost, 1), pct(r.restart_overhead_avoided, 1)])) +
      `<p class="note">${(M.prefix || []).filter((r) => r.check === "recall_monotone_in_ef").map((r) => `${r.dataset}: ${pct(r.frac_queries_violating, 2)} of queries have a recall decrease on the 27-value ef grid (FAISS default search).`).join("<br>")}</p>` : "";
    $("#m-variants").innerHTML = M.variants ? table(["candidate queue", "relative-distance check", "queries with a decrease", "mean R@10 ef=10", "ef=128"],
      M.variants.map((v) => [v.bounded_queue ? "bounded" : "unbounded", v.check_relative_distance ? "on" : "off", `${v.n_queries_with_decrease} (${pct(v.frac_queries_with_decrease, 2)})`, fx(v.mean_recall_ef_min, 4), fx(v.mean_recall_ef_max, 4)])) : `<div class="empty">Not run on this dataset yet.</div>`;
  }

  function conformal() {
    const C = cur().conformal;
    if (!C) { empty($("#c-chart")); $("#c-tiles").innerHTML = ""; return; }
    const ts = $("#c-target"), as = $("#c-alpha");
    if (ts.dataset.ds !== ds) {
      ts.innerHTML = as.innerHTML = "";
      [...new Set(C.single.map((r) => r[0]))].forEach((v) => ts.add(new Option(v, v)));
      [...new Set(C.single.map((r) => r[1]))].forEach((v) => as.add(new Option(v, v)));
      ts.value = C.single.some((r) => r[0] === 0.9) ? 0.9 : ts.options[0].value; as.value = as.options[0].value; ts.dataset.ds = ds;
    }
    const t = +ts.value, a = +as.value;
    const one = C.single.find((r) => r[0] === t && r[1] === a);
    const st = C.settings.filter((r) => r[0] === t && r[1] === a);
    const med = (xs) => { const s = [...xs].sort((p, q) => p - q); return s.length ? s[Math.floor((s.length - 1) / 2)] : null; };
    // ef == null: no ef up to 1024 meets the target for enough calibration queries, so the
    // single budget falls back to exact search (guarantee kept at full cost).
    const exact = one && one[4] == null;
    $("#c-tiles").innerHTML = tile(one ? (exact ? "exact search" : `ef = ${one[4]}`) : "–",
        exact ? `single conformal budget: HNSW cannot reach this target within ef ≤ 1024 (${Math.round(one[3]).toLocaleString()} dist. comps)`
              : `single conformal budget, median over splits (${one ? Math.round(one[3]).toLocaleString() : "–"} dist. comps)`) +
      tile(one ? fx(one[2], 3) : "–", `mean coverage (target ≥ ${1 - a})`) +
      tile(pct(med(st.map((r) => r[5]))), exact ? "median saving vs exact search, Mondrian + resumption (low-risk bins avoid exact search)" : "median saving, Mondrian + resumption") +
      tile(pct(med(st.map((r) => r[6]))), exact ? "median saving vs exact search, Mondrian + restart" : "median saving, Mondrian + restart");
    const ys = st.flatMap((r) => [r[5], r[6]]);
    plot($("#c-chart"), {
      x: { type: "linear", domain: [0.5, 8.5], label: "number of Mondrian bins", fmt: (v) => v },
      y: { type: "linear", domain: [Math.min(...ys, 0) - 0.03, Math.max(...ys, 0) + 0.03], label: "cost saving", fmt: (v) => Math.round(v * 100) + "%" },
      hline: [0],
      series: [["resumption", 5, S(1)], ["restart", 6, S(2)]].map(([n, i, c]) => ({ name: `Mondrian + ${n}`, color: c, size: 3.5, opacity: 0.8,
        points: st.map((r) => ({ x: r[4] + (r[2] === "risk-logistic" ? -0.12 : 0.12) + (r[3] - 16) / 120, y: r[i],
          tip: `${r[4]} bins · score ${r[2]} · ef₀ ${r[3]}<br>saving ${pct(r[i])} · coverage ${fx(r[7], 3)}` })) })),
    });
  }

  function cert() {
    // Dimension panels are synthetic Gaussian sweeps (dataset-independent, stored with the SIFT run);
    // only the real-data table follows the dataset selector.
    const SYN = D.datasets.sift1m.certificate;
    const X = cur().certificate || SYN;
    const g = SYN.gap.filter((r) => r.d != null);
    const B = [["oracle", "needed (oracle)", 6], ["bisector(A=8)", "bisector", 2], ["dual(A=16)", "Lagrangian dual", 7], ["data(A=8)", "PCA box", 3]];
    plot($("#x-dims"), {
      x: { type: "log", domain: [1.6, 80], label: "dimension d", fmt: (v) => v },
      y: { type: "linear", domain: [0, 1.05], label: "fraction of cells scanned", fmt: (v) => Math.round(v * 100) + "%" },
      series: B.map(([b, n, c]) => ({ name: n, color: S(c), line: true, points: g.filter((r) => r.bound === b).map((r) => ({ x: r.d, y: r.frac_cells, tip: `d = ${r.d}: ${pct(r.frac_cells)} of cells` })) })),
    });
    const E = SYN.exact;
    plot($("#x-ratio"), {
      x: { type: "log", domain: [3.2, 40], label: "dimension d", fmt: (v) => v },
      y: { type: "log", domain: [0.3, 6], label: "distance / r₁₀", fmt: (v) => v },
      hline: [1],
      series: [["median_cell_dist_over_rk", "query → cell region", 7], ["median_nearest_point_in_cell_over_rk", "query → nearest point in cell", 1]]
        .map(([k, n, c]) => ({ name: n, color: S(c), line: true, points: E.map((r) => ({ x: r.d, y: r[k], tip: `d = ${r.d}: ${fx(r[k], 2)} · r₁₀<br>cells open under exact distance: ${fx(r.open_exact_cell, 1)} / 128; needed: ${fx(r.cells_with_a_neighbour, 1)}` })) })),
    });
    const real = X.gap.filter((r) => r.d == null);
    $("#x-table").innerHTML = `<h2>${real[0]?.dataset ?? ""}: cells scanned to certify exactness (of 1,024)</h2>` +
      table(["bound", "mean cells", "fraction", "violations"], real.map((r) => [r.bound, fx(r.mean_nprobe, 1), pct(r.frac_cells), r.violations]));
  }

  function updates() {
    const met = $("#u-metric").value, i = { recall: 4, fail: 5, reach: 6 }[met];
    const V = [["usearch-hnsw", "native updates", "HNSW, native delete/insert", 1, ""], ["usearch-hnsw", "explicit rebuild", "HNSW, rebuild", 1, "5 4"],
      ["faiss-ivfflat", "native updates", "IVF-Flat, native delete/insert", 2, ""]];
    const rows = D.churn.filter((r) => r[2] === 16 && r[i] != null);
    const ys = rows.map((r) => r[i]);
    plot($("#u-chart"), {
      x: { type: "linear", domain: [0, 2.05], label: "fraction of points replaced", fmt: (v) => Math.round(v * 100) + "%" },
      y: { type: "linear", domain: [Math.max(0, Math.min(...ys) - 0.03), Math.min(1, Math.max(...ys) + 0.03)], label: { fail: "failure rate", recall: "mean recall@10", reach: "self-reachable points" }[met], fmt: (v) => Math.round(v * 100) + "%" },
      series: V.map(([b, v, n, c, dash]) => ({ name: n, color: S(c), line: true, dash,
        points: rows.filter((r) => r[0] === b && r[1] === v).map((r) => ({ x: r[3], y: r[i], tip: `${pct(r[3], 0)} replaced: ${pct(r[i])}` })) })),
    });
  }

  ["#t-index", "#t-budget", "#t-tau", "#h-ef0", "#r-mode", "#r-metric", "#c-target", "#c-alpha", "#u-metric"].forEach((s) => $(s).addEventListener("input", render));
  const VIEWS = { overview, tails, hardness, resume, monotone, conformal, cert, updates };
  function render() { hideTip(); VIEWS[tab](); }
  addEventListener("resize", () => { clearTimeout(render._t); render._t = setTimeout(render, 150); });
  render();
})();
