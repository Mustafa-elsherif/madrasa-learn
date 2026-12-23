"use strict";
(function () {
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  const fmt = new Intl.NumberFormat("en-US");
  const pct = (v, d = 0) => (100 * v).toFixed(d) + "%";
  let data, module = "BBB", step = 2, reveal = false;

  function el(tag, text, cls) {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  }
  function svg(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.append(e);
    return e;
  }
  const day = () => data.checkpoints[step];
  const view = () => data.modules[module][String(day())];

  function tiles(v) {
    $("t-enrolled").textContent = fmt.format(v.enrolled);
    $("t-enrolled-note").textContent = pct(v.at_risk_share) + " of them went on to fail or withdraw";
    $("t-contact").textContent = fmt.format(v.contact);
    $("t-caught").textContent = fmt.format(v.caught);
    $("t-caught-note").textContent = pct(v.caught / v.contact) + " of the calls, against " + pct(v.at_risk_share) + " if chosen at random";
    $("t-silent").textContent = fmt.format(v.silent_two_weeks);
  }

  function list(v) {
    $("list-title").textContent = `Call first: ${module}, day ${day()}`;
    $("students").replaceChildren(...v.list.map((s) => {
      const li = el("li"), why = el("span", s.why.length ? s.why.join("; ") : "several small signals together", "why");
      const risk = el("span", undefined, "risk"), bar = el("span", undefined, "bar"), b = el("b");
      b.style.width = pct(s.risk, 1);
      bar.append(b);
      risk.append(el("span", pct(s.risk) + " risk"), bar);
      const bad = s.result === "Fail" || s.result === "Withdrawn";
      const left = s.left_on !== null ? `, left on day ${s.left_on}` : "";
      const badge = el("span", (s.result === "Withdrawn" ? "Withdrew" : s.result === "Fail" ? "Failed" : s.result === "Distinction" ? "Passed with distinction" : "Passed") + left, "badge " + (bad ? "bad" : "good"));
      li.append(why, risk, badge);
      return li;
    }));
    $("students").classList.toggle("hidden", !reveal);
  }

  function frame(box, h = 230) {
    const w = box.clientWidth || 600;
    box.replaceChildren();
    box.setAttribute("viewBox", `0 0 ${w} ${h}`);
    return w;
  }

  function hist(v) {
    const box = $("hist"), h = box.clientHeight || 230, w = frame(box, h), m = { l: 36, r: 8, t: 10, b: 26 };
    const top = Math.max(...v.histogram), bw = (w - m.l - m.r) / 10;
    const Y = (n) => h - m.b - n / top * (h - m.t - m.b);
    [0, top].forEach((n) => { svg("text", { x: m.l - 6, y: Y(n) + 4, "text-anchor": "end" }, box).textContent = fmt.format(n); });
    v.histogram.forEach((n, i) => {
      const r = svg("rect", { class: "col" + (i >= 8 ? " hot" : ""), x: m.l + i * bw + 2, width: bw - 4, y: Y(n), height: Math.max(h - m.b - Y(n), 0), rx: 4 }, box);
      svg("title", {}, r).textContent = `${i * 10}–${i * 10 + 10}%: ${fmt.format(n)} students`;
    });
    [[0, "start"], [50, "middle"], [100, "end"]].forEach(([p, anchor]) => {
      svg("text", { x: m.l + p / 10 * bw, y: h - 6, "text-anchor": anchor }, box).textContent = p + "%";
    });
  }

  function lines(id, series, lo, hi, ticks, label) {
    const box = $(id), h = 230, w = frame(box, h), m = { l: 44, r: 12, t: 12, b: 26 };
    const X = (i) => m.l + i * (w - m.l - m.r) / (data.checkpoints.length - 1);
    const Y = (v) => h - m.b - (v - lo) / (hi - lo) * (h - m.t - m.b);
    ticks.forEach((v) => {
      svg("line", { class: "grid", x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v) }, box);
      svg("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, box).textContent = label(v);
    });
    const last = data.checkpoints.length - 1;
    const shown = w < 520 ? [0, 3, last] : [0, 2, 4, 6, last];
    shown.forEach((i) => {
      const anchor = i === 0 ? "start" : i === last ? "end" : "middle";
      svg("text", { x: X(i), y: h - 6, "text-anchor": anchor }, box).textContent = "day " + data.checkpoints[i];
    });
    svg("line", { class: "now", x1: X(step), x2: X(step), y1: m.t, y2: h - m.b }, box);
    for (const [cls, values] of series) {
      svg("polyline", { class: cls, points: values.map((v, i) => `${X(i)},${Y(v)}`).join(" ") }, box);
      if (cls === "l1") {
        const dot = svg("circle", { class: "dot", cx: X(step), cy: Y(values[step]), r: 5 }, box);
        svg("title", {}, dot).textContent = label(values[step]);
      }
    }
  }

  function charts() {
    lines("auc", [["l3", data.auc["Days since last active"]], ["l2", data.auc["Linear"]], ["l1", data.auc[data.chosen]]],
          0.6, 1, [0.6, 0.7, 0.8, 0.9, 1], (v) => v.toFixed(2));
    lines("reach", [["l3", data.capacity["Days since last active"]], ["l1", data.capacity[data.chosen]]],
          0, 0.4, [0, 0.1, 0.2, 0.3, 0.4], (v) => pct(v));
  }

  function lead() {
    const l = data.lead_time;
    const items = [
      [pct(l.warned_before_leaving), `of ${fmt.format(l.students)} students who withdrew after day 14 were on a call list before they left`],
      [`${Math.round(l.median_days_of_warning)} days`, "median warning for them, between the first call and leaving"],
      [pct(l.warned_two_weeks_or_more), "were flagged at least two weeks before they left"],
    ];
    $("lead").replaceChildren(...items.map(([b, t]) => { const li = el("li"); li.append(el("b", b), document.createTextNode(t)); return li; }));
  }

  function fairness() {
    const names = { gender: "Gender", disability: "Declared disability", age_band: "Age", deprivation: "Area deprivation" };
    const rows = [];
    for (const [key, groups] of Object.entries(data.fairness)) {
      const head = el("tr", undefined, "head"), cell = el("td", names[key] || key);
      cell.colSpan = 7;
      head.append(cell);
      rows.push(head);
      for (const [g, s] of Object.entries(groups)) {
        const tr = el("tr");
        const label = { F: "Women", M: "Men", Y: "Yes", N: "No" }[g] || g;
        [label, fmt.format(s.rows), pct(s.at_risk_share), pct(s.mean_predicted), s.auc.toFixed(3), pct(s.flagged_share, 1), pct(s.reached)]
          .forEach((t, i) => tr.append(el(i ? "td" : "th", t)));
        tr.firstChild.scope = "row";
        rows.push(tr);
      }
    }
    $("fair").replaceChildren(...rows);
    const g = data.fairness.gender;
    $("fair-note").textContent = `It ranks women less well than men (AUC ${g.F.auc.toFixed(2)} against ${g.M.auc.toFixed(2)}), and it calls students from the most deprived areas more often, in line with their higher rate of failing or withdrawing. A tutor team should watch both.`;
  }

  function remember() {
    const hash = `#${module}/${day()}${reveal ? "/shown" : ""}`;
    if (location.hash !== hash) history.replaceState(null, "", hash);
  }
  function fromAddress() {
    const [m, d, r] = location.hash.slice(1).split("/");
    if (m in data.modules) module = m;
    const i = data.checkpoints.indexOf(Number(d));
    if (i >= 0) step = i;
    reveal = r === "shown";
  }

  function show() {
    for (const b of $("modules").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.module === module));
    $("day").value = String(step);
    $("day-label").textContent = String(day());
    $("reveal").setAttribute("aria-pressed", String(reveal));
    $("reveal").textContent = reveal ? "Hide what happened" : "Show what happened";
    const v = view();
    tiles(v); list(v); hist(v); charts();
    remember();
  }

  async function start() {
    const r = await fetch("data.json");
    if (!r.ok) throw new Error("data.json");
    data = await r.json();
    for (const m of Object.keys(data.modules)) {
      const b = el("button", m);
      b.type = "button";
      b.dataset.module = m;
      b.addEventListener("click", () => { module = m; show(); });
      $("modules").append(b);
    }
    $("day").max = String(data.checkpoints.length - 1);
    fromAddress();
    $("day").addEventListener("input", (e) => { step = Number(e.target.value); show(); });
    $("reveal").addEventListener("click", () => { reveal = !reveal; show(); });
    window.addEventListener("hashchange", () => { fromAddress(); show(); });
    lead(); fairness(); show();
    new ResizeObserver(() => { hist(view()); charts(); }).observe($("trust"));
  }

  start().catch((e) => { $("list-title").textContent = "The data could not be loaded (" + e.message + ")."; });
})();
