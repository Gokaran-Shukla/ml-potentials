/* Topic widgets for ML Potentials Mastery: one function per ":::widget name args" block.
 * Each receives (element, argString). All physics is computed in the page (no server). */
(function () {
  "use strict";
  const W = (window.QWidgets = window.QWidgets || {});
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const PI = Math.PI;
  const COLORS = ["#3b6fd8", "#e2552e", "#2aa36b", "#9b59b6", "#d6a21a", "#16a2b8", "#c2185b"];
  function head(el, title, sub) {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Interactive</span><b>${title}</b></div>${sub ? `<div class="muted small">${sub}</div>` : ""}<div class="w-body"></div>`;
    return el.querySelector(".w-body");
  }
  function canvas(parent, w, h) {
    const c = document.createElement("canvas"); c.className = "w-canvas"; c.style.maxWidth = w + "px"; c.style.aspectRatio = `${w} / ${h}`;
    parent.appendChild(c);
    const ctx = c.getContext("2d");
    const fit = () => { const dpr = window.devicePixelRatio || 1, cw = c.clientWidth || w; c.width = cw * dpr; c.height = (cw * h / w) * dpr; ctx.setTransform(dpr * cw / w, 0, 0, dpr * cw / w, 0, 0); };
    fit();
    return { c, ctx, fit, w, h };
  }
  function bars(values, labels, opts = {}) {
    const max = opts.max || Math.max(...values, 1e-9);
    return `<div class="cm-hist">${values.map((v, i) => `<div class="hb"><div class="hb-col"><div class="hb-bar" style="height:${(v / max) * 100}%;${opts.color ? "background:" + opts.color : ""}"></div></div><div class="hb-v">${opts.fmt ? opts.fmt(v) : (v * 100).toFixed(1) + "%"}</div><div class="hb-k">${labels[i]}</div></div>`).join("")}</div>`;
  }
  /* sliders: defs = [[key, label, min, max, step, value, fmt?], ...]; returns {get(), el} */
  function sliders(parent, defs, onchange) {
    const box = document.createElement("div"); box.className = "w-sliders";
    defs.forEach(([k, lab, mn, mx, st, val]) => {
      const r = document.createElement("div"); r.className = "w-row";
      r.innerHTML = `<span class="w-lab">${lab}</span><input type="range" data-k="${k}" min="${mn}" max="${mx}" step="${st}" value="${val}"><span class="w-val" data-v="${k}"></span>`;
      box.appendChild(r);
    });
    parent.appendChild(box);
    const get = () => { const o = {}; box.querySelectorAll("input").forEach((i) => (o[i.dataset.k] = +i.value)); return o; };
    const show = () => { const v = get(); defs.forEach(([k, , , , st, , fmt]) => { box.querySelector(`[data-v="${k}"]`).textContent = fmt ? fmt(v[k]) : (+v[k]).toFixed(Math.max(0, -Math.floor(Math.log10(+st || 1)))); }); };
    box.querySelectorAll("input").forEach((i) => i.addEventListener("input", () => { show(); onchange(); }));
    show();
    return { get, box, set: (k, v) => { box.querySelector(`[data-k="${k}"]`).value = v; show(); } };
  }
  /* line plot.  spec = {xlim:[a,b], ylim:[c,d], xlabel, ylabel, series:[{x:[],y:[],color,dash,width,label,fill,points}], vlines:[{x,color,label}], hlines, logy} */
  function plot(cv, spec) {
    const c = cv.ctx, Wd = cv.w, Ht = cv.h, L = 56, R = 12, T = 14, B = 34;
    const ink = css("--ink") || "#222", muted = css("--muted") || "#888", line = css("--line") || "#ddd";
    c.clearRect(0, 0, Wd, Ht);
    const [x0, x1] = spec.xlim, [y0, y1] = spec.ylim;
    const ly = spec.logy;
    const fy = (y) => (ly ? Math.log10(Math.max(y, 1e-300)) : y);
    const Y0 = fy(y0), Y1 = fy(y1);
    const px = (x) => L + ((x - x0) / (x1 - x0)) * (Wd - L - R);
    const py = (y) => T + (1 - (fy(y) - Y0) / (Y1 - Y0)) * (Ht - T - B);
    c.strokeStyle = line; c.lineWidth = 1; c.font = "11px system-ui"; c.fillStyle = muted;
    const nice = (a, b, n) => { const span = b - a, st = Math.pow(10, Math.floor(Math.log10(span / n))); const m = span / st / n; const step = st * (m > 5 ? 10 : m > 2 ? 5 : m > 1 ? 2 : 1); const out = []; for (let v = Math.ceil(a / step) * step; v <= b + 1e-9 * step; v += step) out.push(+v.toFixed(10)); return out; };
    const fmt = (v) => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(0) : +v.toPrecision(4) + "");
    nice(x0, x1, 6).forEach((v) => { c.beginPath(); c.moveTo(px(v), T); c.lineTo(px(v), Ht - B); c.stroke(); c.fillText(fmt(v), px(v) - 10, Ht - B + 14); });
    c.textAlign = "right";
    if (ly) { for (let e = Math.ceil(Y0); e <= Y1; e++) { c.beginPath(); c.moveTo(L, py(10 ** e)); c.lineTo(Wd - R, py(10 ** e)); c.stroke(); c.fillText("1e" + e, L - 4, py(10 ** e) + 4); } }
    else nice(y0, y1, 5).forEach((v) => { c.beginPath(); c.moveTo(L, py(v)); c.lineTo(Wd - R, py(v)); c.stroke(); c.fillText(fmt(v), L - 4, py(v) + 4); });
    c.textAlign = "left";
    c.strokeStyle = ink; c.beginPath(); c.moveTo(L, T); c.lineTo(L, Ht - B); c.lineTo(Wd - R, Ht - B); c.stroke();
    c.fillStyle = ink; c.font = "12px system-ui";
    if (spec.xlabel) c.fillText(spec.xlabel, (L + Wd - R) / 2 - c.measureText(spec.xlabel).width / 2, Ht - 6);
    if (spec.ylabel) { c.save(); c.translate(11, (T + Ht - B) / 2 + c.measureText(spec.ylabel).width / 2); c.rotate(-PI / 2); c.fillText(spec.ylabel, 0, 0); c.restore(); }
    c.save(); c.beginPath(); c.rect(L, T - 2, Wd - L - R, Ht - T - B + 4); c.clip();
    (spec.vlines || []).forEach((v) => { c.strokeStyle = v.color || muted; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(px(v.x), T); c.lineTo(px(v.x), Ht - B); c.stroke(); c.setLineDash([]); if (v.label) { c.fillStyle = v.color || muted; c.fillText(v.label, px(v.x) + 3, T + 12); } });
    (spec.hlines || []).forEach((v) => { c.strokeStyle = v.color || muted; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(L, py(v.y)); c.lineTo(Wd - R, py(v.y)); c.stroke(); c.setLineDash([]); if (v.label) { c.fillStyle = v.color || muted; c.fillText(v.label, Wd - R - c.measureText(v.label).width - 2, py(v.y) - 3); } });
    (spec.series || []).forEach((s, k) => {
      const col = s.color || COLORS[k % COLORS.length];
      if (s.points) { c.fillStyle = col; s.x.forEach((x, i) => { if (isFinite(s.y[i])) { c.beginPath(); c.arc(px(x), py(s.y[i]), s.r || 2.5, 0, 2 * PI); c.fill(); } }); return; }
      c.strokeStyle = col; c.lineWidth = s.width || 2; c.setLineDash(s.dash || []);
      c.beginPath(); let started = false;
      s.x.forEach((x, i) => { const y = s.y[i]; if (!isFinite(y)) { started = false; return; } if (!started) { c.moveTo(px(x), py(y)); started = true; } else c.lineTo(px(x), py(y)); });
      c.stroke(); c.setLineDash([]);
      if (s.fill) { c.globalAlpha = 0.15; c.fillStyle = col; c.lineTo(px(s.x[s.x.length - 1]), py(ly ? y0 : Math.max(y0, 0))); c.lineTo(px(s.x[0]), py(ly ? y0 : Math.max(y0, 0))); c.fill(); c.globalAlpha = 1; }
    });
    c.restore();
    let ly0 = T + 4; c.font = "11px system-ui";
    (spec.series || []).forEach((s, k) => { if (!s.label) return; const col = s.color || COLORS[k % COLORS.length]; c.fillStyle = col; c.fillRect(Wd - R - 130, ly0, 12, 3); c.fillStyle = ink; c.fillText(s.label, Wd - R - 114, ly0 + 5); ly0 += 14; });
    return { px, py };
  }
  const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
  const fermi = (E, mu, kT) => (kT <= 0 ? (E < mu ? 1 : E > mu ? 0 : 0.5) : 1 / (Math.exp(Math.max(-700, Math.min(700, (E - mu) / kT))) + 1));
  const trapz = (y, x) => { let s = 0; for (let i = 1; i < x.length; i++) s += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]); return s; };
  W._util = { head, canvas, bars, esc, css, sliders, plot, linspace, fermi, trapz, COLORS };
  const redraw = (cvs, draw) => { document.addEventListener("cu-theme", draw); window.addEventListener("resize", () => { cvs.forEach((c) => c.fit()); draw(); }); };


  const out = (b) => { const o = document.createElement("div"); o.className = "w-read"; b.appendChild(o); return o; };
  const fc = (r, rc) => (r < rc ? 0.5 * (1 + Math.cos(PI * r / rc)) : 0);
  const env = (r, rc, p) => { const x = r / rc; return x < 1 ? 1 - (p + 1) * (p + 2) / 2 * x ** p + p * (p + 2) * x ** (p + 1) - p * (p + 1) / 2 * x ** (p + 2) : 0; };
  const f2 = (v) => v.toFixed(2);
  function dot(c, x, y, r, col) { c.fillStyle = col; c.beginPath(); c.arc(x, y, r, 0, 2 * PI); c.fill(); }

  W.eos = function (el) {
    const b = head(el, "Error amplification: a small energy error, its forces and its force constants",
      "A Morse curve (the 'DFT' energy) and a model that differs by a ripple of amplitude δ and length ℓ. The energy looks perfect; look at the derivatives.");
    const s = sliders(b, [["d", "ripple amplitude δ (meV)", 0, 20, 0.5, 5], ["l", "ripple length ℓ (Å)", 0.03, 0.4, 0.01, 0.1]], draw);
    const c1 = canvas(b, 620, 200), c2 = canvas(b, 620, 200), c3 = canvas(b, 620, 200), o = out(b);
    const D = 3, a = 1.6, r0 = 2.35, x = linspace(1.9, 3.6, 400);
    const E = (r) => D * ((1 - Math.exp(-a * (r - r0))) ** 2 - 1), F = (r) => -2 * D * a * Math.exp(-a * (r - r0)) * (1 - Math.exp(-a * (r - r0))), K = (r) => { const y = Math.exp(-a * (r - r0)); return 2 * D * a * a * (2 * y * y - y); };
    function draw() {
      const v = s.get(), d = v.d / 1000, l = v.l;
      plot(c1, { xlim: [1.9, 3.6], ylim: [-3.2, 0], xlabel: "distance r (Å)", ylabel: "E (eV)", series: [{ x, y: x.map(E), label: "reference" }, { x, y: x.map((r) => E(r) + d * Math.sin(r / l)), label: "model", dash: [5, 4] }] });
      plot(c2, { xlim: [1.9, 3.6], ylim: [-3.5, 6], xlabel: "distance r (Å)", ylabel: "force (eV/Å)", series: [{ x, y: x.map(F) }, { x, y: x.map((r) => F(r) - d / l * Math.cos(r / l)), dash: [5, 4] }] });
      plot(c3, { xlim: [1.9, 3.6], ylim: [-10, 40], xlabel: "distance r (Å)", ylabel: "E'' (eV/Å²)", series: [{ x, y: x.map(K) }, { x, y: x.map((r) => K(r) - d / l / l * Math.sin(r / l)), dash: [5, 4] }] });
      o.innerHTML = `Errors: energy <b>${v.d} meV</b>, force δ/ℓ = <b>${(1000 * d / l).toFixed(0)} meV/Å</b>, force constant δ/ℓ² = <b>${(d / l / l).toFixed(2)} eV/Å²</b> (reference at the minimum: ${K(r0).toFixed(1)}).`;
    }
    redraw([c1, c2, c3], draw); draw();
  };

  W.invariants = function (el) {
    const b = head(el, "What changes when a structure is rotated?", "Rotate the cluster, or displace one atom. Coordinates and forces change; distances, angles, the energy and the descriptors do not change under rotation.");
    const s = sliders(b, [["t", "rotation angle (°)", 0, 360, 1, 25], ["m", "move atom 3 (Å)", -0.5, 0.5, 0.01, 0]], draw);
    const cv = canvas(b, 620, 280), o = out(b);
    function draw() {
      const v = s.get(), t = v.t * PI / 180, c = cv.ctx, ink = css("--ink"); c.clearRect(0, 0, 620, 280);
      const P0 = [[0, 0], [1.3, 0.1], [-0.4, 1.25 + v.m], [-0.7, -1.1]], P = P0.map(([x, y]) => [x * Math.cos(t) - y * Math.sin(t), x * Math.sin(t) + y * Math.cos(t)]);
      let E = 0; const F = P.map(() => [0, 0]);
      for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) { const dx = P[j][0] - P[i][0], dy = P[j][1] - P[i][1], r = Math.hypot(dx, dy), y = Math.exp(-1.8 * (r - 1.35)); E += 2 * ((1 - y) ** 2 - 1); const f = 2 * 2 * 1.8 * y * (1 - y) / r; F[i][0] += f * dx; F[i][1] += f * dy; F[j][0] -= f * dx; F[j][1] -= f * dy; }
      const X = (p) => 170 + p[0] * 62, Y = (p) => 140 - p[1] * 62;
      P.forEach((p, i) => { if (i) { c.strokeStyle = css("--line"); c.lineWidth = 4; c.beginPath(); c.moveTo(X(P[0]), Y(P[0])); c.lineTo(X(p), Y(p)); c.stroke(); } });
      P.forEach((p, i) => { dot(c, X(p), Y(p), 13, i ? COLORS[0] : COLORS[1]); c.fillStyle = "#fff"; c.font = "bold 12px system-ui"; c.fillText(i + "", X(p) - 3, Y(p) + 4);
        c.strokeStyle = COLORS[2]; c.lineWidth = 2.5; const k = 14, x2 = X(p) + F[i][0] * k, y2 = Y(p) - F[i][1] * k; c.beginPath(); c.moveTo(X(p), Y(p)); c.lineTo(x2, y2); c.stroke(); dot(c, x2, y2, 3.5, COLORS[2]); });
      const r = [1, 2, 3].map((i) => Math.hypot(P[i][0] - P[0][0], P[i][1] - P[0][1])), G2 = r.reduce((q, x) => q + Math.exp(-2 * (x - 1.2) ** 2) * fc(x, 3), 0);
      let G5 = 0; for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) { const p = P[i + 1], q = P[j + 1]; G5 += (1 + (p[0] * q[0] + p[1] * q[1]) / r[i] / r[j]) * fc(r[i], 3) * fc(r[j], 3); }
      c.fillStyle = ink; c.font = "13px system-ui"; const L = [["changes with rotation", css("--muted")], ["x₁ = " + P[1][0].toFixed(3) + ",  y₁ = " + P[1][1].toFixed(3)], ["F₁ = (" + F[1][0].toFixed(2) + ", " + F[1][1].toFixed(2) + ") eV/Å"], [""], ["does not change", css("--muted")], ["r₀₁ = " + r[0].toFixed(3) + " Å"], ["|F₁| = " + Math.hypot(...F[1]).toFixed(3) + " eV/Å"], ["energy = " + E.toFixed(4) + " eV"], ["G²(atom 0) = " + G2.toFixed(4)], ["G⁵(atom 0) = " + G5.toFixed(4)]];
      L.forEach(([q, col], i) => { c.fillStyle = col || ink; c.fillText(q, 370, 45 + i * 21); });
      o.innerHTML = `Sum of forces = (${(F.reduce((a, f) => a + f[0], 0) + 0).toFixed(3)}, ${(F.reduce((a, f) => a + f[1], 0) + 0).toFixed(3)}): zero by translation invariance. Green lines: forces, which rotate with the cluster (equivariance).`.replace(/-0\.000/g, "0.000");
    }
    redraw([cv], draw); draw();
  };

  W.cutoffs = function (el) {
    const b = head(el, "Cutoff functions and their derivatives", "The cosine cutoff has a finite second derivative at r_c; the polynomial envelope does not.");
    const s = sliders(b, [["rc", "cutoff r_c (Å)", 3, 8, 0.1, 5], ["p", "polynomial order p", 2, 12, 1, 6]], draw);
    const c1 = canvas(b, 620, 210), c2 = canvas(b, 620, 210), o = out(b);
    function draw() {
      const v = s.get(), x = linspace(0.01, 8, 500), h = 0.01, d2 = (f) => x.map((r) => (f(r + h) - 2 * f(r) + f(r - h)) / h / h), A = (r) => fc(r, v.rc), B = (r) => env(r, v.rc, v.p);
      plot(c1, { xlim: [0, 8], ylim: [0, 1.05], xlabel: "r (Å)", ylabel: "f(r)", vlines: [{ x: v.rc, label: "r_c" }], series: [{ x, y: x.map(A), label: "cosine" }, { x, y: x.map(B), label: "polynomial" }] });
      plot(c2, { xlim: [0, 8], ylim: [-1.5, 1.5], xlabel: "r (Å)", ylabel: "f''(r) (1/Å²)", vlines: [{ x: v.rc }], series: [{ x, y: d2(A) }, { x, y: d2(B) }] });
      o.innerHTML = `Jump of f'' at r_c: cosine <b>${(PI * PI / 2 / v.rc / v.rc).toFixed(3)} Å⁻²</b>, polynomial <b>0</b>. Neighbours inside r_c: about ${Math.round(4 / 3 * PI * v.rc ** 3 * 0.05)} in bulk silicon, ${Math.round(PI * v.rc ** 2 * 0.382)} in a graphene sheet.`;
    }
    redraw([c1, c2], draw); draw();
  };

  W.learningcurve = function (el) {
    const b = head(el, "Learning curves", "Error = a·n^(−b) + floor. The floor is the model bias or label noise.");
    const s = sliders(b, [["a", "prefactor a (meV/Å)", 100, 2000, 10, 600], ["b", "exponent b", 0.1, 1, 0.01, 0.4], ["f", "floor (meV/Å)", 0, 60, 1, 10], ["n", "your data set, log₁₀ n", 1, 5, 0.05, 2.5]], draw);
    const cv = canvas(b, 620, 280), o = out(b);
    function draw() {
      const v = s.get(), lg = linspace(1, 5, 120), e = lg.map((q) => v.a * 10 ** (-v.b * q) + v.f), n = 10 ** v.n, en = v.a * n ** -v.b + v.f, need = 20 > v.f ? (v.a / (20 - v.f)) ** (1 / v.b) : Infinity;
      plot(cv, { xlim: [1, 5], ylim: [1, 2000], logy: true, xlabel: "log₁₀(number of structures)", ylabel: "force error (meV/Å)", vlines: [{ x: v.n, label: "you" }], series: [{ x: lg, y: e, label: "this model" }, { x: lg, y: lg.map(() => 20), dash: [3, 4], label: "target 20 meV/Å" }] });
      o.innerHTML = `With ${n.toFixed(0)} structures: <b>${en.toFixed(1)} meV/Å</b>. ` + (isFinite(need) ? `The target of 20 meV/Å needs about <b>${need > 1e7 ? need.toExponential(1) : Math.ceil(need).toLocaleString()}</b> structures.` : "The target lies below the floor: more data cannot reach it. Change the model or the labels.");
    }
    redraw([cv], draw); draw();
  };

  W.acsf = function (el) {
    const b = head(el, "Symmetry functions", "First plot: the radial function. Second plot: the angular factor. Choose parameters and see what part of space each function resolves.");
    const s = sliders(b, [["eta", "η (Å⁻²)", 0.05, 12, 0.05, 2], ["Rs", "centre R_s (Å)", 0, 5, 0.05, 2.4], ["z", "ζ", 1, 32, 1, 4], ["rc", "cutoff (Å)", 3, 8, 0.1, 5]], draw);
    const c1 = canvas(b, 620, 210), c2 = canvas(b, 620, 210), o = out(b);
    function draw() {
      const v = s.get(), x = linspace(0, 8, 400), t = linspace(0, 180, 300), g = (r) => Math.exp(-v.eta * (r - v.Rs) ** 2) * fc(r, v.rc), A = (l) => t.map((q) => 2 ** (1 - v.z) * (1 + l * Math.cos(q * PI / 180)) ** v.z);
      const si = [[4, 2.35], [12, 3.84], [12, 4.5], [6, 5.43]], gr = [[3, 1.42], [6, 2.46], [3, 2.84], [6, 3.76]], sum = (S) => S.reduce((q, [n, r]) => q + n * g(r), 0);
      plot(c1, { xlim: [0, 8], ylim: [0, 1.05], xlabel: "r (Å)", ylabel: "radial term", vlines: [{ x: v.rc, label: "r_c" }], series: [{ x, y: x.map(g), fill: true }] });
      plot(c2, { xlim: [0, 180], ylim: [0, 2.05], xlabel: "angle θ (degrees)", ylabel: "angular term", vlines: [{ x: 109.47, label: "sp³" }, { x: 120, color: COLORS[2] }], series: [{ x: t, y: A(1), label: "λ = +1" }, { x: t, y: A(-1), label: "λ = −1" }] });
      o.innerHTML = `G² for an atom in silicon: <b>${sum(si).toFixed(3)}</b>; in graphene: <b>${sum(gr).toFixed(3)}</b>. Angular width √(2/ζ) = ${(Math.sqrt(2 / v.z) * 180 / PI).toFixed(0)}°. The green line marks 120° (sp²).`;
    }
    redraw([c1, c2], draw); draw();
  };

  function solve(A, y) { const n = y.length, M = A.map((r, i) => r.concat(y[i])); for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; [M[i], M[p]] = [M[p], M[i]]; for (let k = i + 1; k < n; k++) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j]; } } const x = Array(n).fill(0); for (let i = n - 1; i >= 0; i--) { x[i] = M[i][n]; for (let j = i + 1; j < n; j++) x[i] -= M[i][j] * x[j]; x[i] /= M[i][i]; } return x; }
  W.gp = function (el) {
    const b = head(el, "Gaussian process on a potential curve: click to add a DFT point", "The band is ±2 standard deviations. It does not depend on the energies, only on where the points are.");
    const s = sliders(b, [["l", "length scale ℓ (Å)", 0.1, 1.5, 0.01, 0.45], ["sf", "prior amplitude (eV)", 0.3, 4, 0.1, 2], ["sn", "noise σ (eV)", 0.001, 0.5, 0.001, 0.02]], draw);
    const cv = canvas(b, 620, 300), row = document.createElement("div"); row.innerHTML = '<button class="btn small" data-a="next">Add the most uncertain point</button> <button class="btn ghost small" data-a="reset">Reset</button>'; b.appendChild(row); const o = out(b);
    const E = (r) => 2 * ((1 - Math.exp(-1.5 * (r - 2.2))) ** 2 - 1), xs = linspace(1.7, 5, 160); let X = [2.1, 2.9], map = null, sd = [];
    const post = (v) => { const k = (a, c) => v.sf ** 2 * Math.exp(-((a - c) ** 2) / 2 / v.l ** 2), K = X.map((a, i) => X.map((c, j) => k(a, c) + (i === j ? v.sn ** 2 : 0))), al = solve(K, X.map(E)); return xs.map((x) => { const q = X.map((a) => k(x, a)), w = solve(K, q); return [q.reduce((t, z, i) => t + z * al[i], 0), Math.sqrt(Math.max(0, v.sf ** 2 - q.reduce((t, z, i) => t + z * w[i], 0)))]; }); };
    function draw() {
      const P = post(s.get()); sd = P.map((p) => p[1]); const up = P.map((p) => p[0] + 2 * p[1]), lo = P.map((p) => p[0] - 2 * p[1]);
      map = plot(cv, { xlim: [1.7, 5], ylim: [-4, 4], xlabel: "distance (Å)", ylabel: "energy (eV)", series: [{ x: xs, y: xs.map(E), label: "true energy", color: css("--muted"), dash: [5, 4] }, { x: xs, y: P.map((p) => p[0]), label: "GP mean", color: COLORS[0] }, { x: xs, y: up, color: COLORS[4], width: 1, label: "±2σ" }, { x: xs, y: lo, color: COLORS[4], width: 1 }, { x: X, y: X.map(E), points: true, r: 5, color: COLORS[1] }] });
      const c = cv.ctx; c.save(); c.globalAlpha = 0.13; c.fillStyle = COLORS[4]; c.beginPath(); xs.forEach((x, i) => { const y = Math.max(14, Math.min(266, map.py(up[i]))); i ? c.lineTo(map.px(x), y) : c.moveTo(map.px(x), y); }); for (let i = xs.length - 1; i >= 0; i--) c.lineTo(map.px(xs[i]), Math.max(14, Math.min(266, map.py(lo[i])))); c.fill(); c.restore();
      o.innerHTML = `${X.length} points · largest σ = <b>${Math.max(...sd).toFixed(3)} eV</b> · largest true error = <b>${Math.max(...P.map((p, i) => Math.abs(p[0] - E(xs[i])))).toFixed(3)} eV</b>`;
    }
    cv.c.style.cursor = "crosshair"; cv.c.addEventListener("click", (e) => { const r = cv.c.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * 620, v = 1.7 + ((x - 56) / (620 - 68)) * 3.3; if (v > 1.7 && v < 5 && X.length < 25) { X.push(v); draw(); } });
    row.addEventListener("click", (e) => { const a = e.target.dataset.a; if (a === "reset") X = [2.1, 2.9]; else if (a === "next" && X.length < 25) X.push(xs[sd.indexOf(Math.max(...sd))]); draw(); });
    redraw([cv], draw); draw();
  };

  W.densitytrick = function (el) {
    const b = head(el, "Cost of many-body terms", "Explicit sums over tuples of neighbours against the density trick (one sum over neighbours, then products of a fixed number K of coefficients).");
    const s = sliders(b, [["rc", "cutoff (Å)", 3, 9, 0.1, 5.5], ["K", "one-particle basis size K", 10, 200, 5, 60]], draw);
    const cv = canvas(b, 620, 280), o = out(b);
    function draw() {
      const v = s.get(), n = Math.max(4, Math.round(4 / 3 * PI * v.rc ** 3 * 0.05)), C = (a, k) => { let r = 1; for (let i = 0; i < k; i++) r = r * (a - i) / (i + 1); return r; }, nu = [1, 2, 3, 4, 5], d = nu.map((k) => C(n, k) * v.K), t = nu.map((k) => n * v.K + 3 * v.K * k * 10);
      plot(cv, { xlim: [0.8, 5.2], ylim: [100, Math.max(...d) * 2], logy: true, xlabel: "correlation order ν (body order ν + 1)", ylabel: "operations per atom", series: [{ x: nu, y: d, label: "explicit tuples" }, { x: nu, y: t, label: "density trick" }, { x: nu, y: d, points: true, r: 5, color: COLORS[0] }, { x: nu, y: t, points: true, r: 5, color: COLORS[1] }] });
      o.innerHTML = `Bulk silicon density: <b>${n} neighbours</b>. Pairs: ${C(n, 2).toLocaleString()}, triples: ${C(n, 3).toLocaleString()}, quadruples: ${C(n, 4).toLocaleString()}. At ν = 4 the density trick is about <b>${Math.round(d[3] / t[3]).toLocaleString()}×</b> cheaper (order of magnitude).`;
    }
    redraw([cv], draw); draw();
  };

  W.receptive = function (el) {
    const b = head(el, "Receptive field of a message-passing network", "Two layers of a material seen from the side. Orange: the central atom. Colours: atoms whose positions can influence its features after T layers. Information travels only along edges shorter than r_c.");
    const s = sliders(b, [["rc", "cutoff r_c (Å)", 1.6, 8, 0.1, 3], ["T", "layers T", 1, 6, 1, 2], ["d", "interlayer distance (Å)", 3, 8, 0.1, 3.4]], draw);
    const cv = canvas(b, 620, 230), o = out(b);
    function draw() {
      const v = s.get(), c = cv.ctx; c.clearRect(0, 0, 620, 230); const P = []; for (let l = 0; l < 2; l++) for (let i = -14; i <= 14; i++) P.push([i * 1.42 + l * 0.5, l * v.d]);
      const c0 = 14, hop = P.map(() => -1); hop[c0] = 0; let fr = [c0]; for (let t = 1; t <= v.T; t++) { const nx = []; P.forEach((p, k) => { if (hop[k] < 0 && fr.some((q) => Math.hypot(P[q][0] - p[0], P[q][1] - p[1]) < v.rc)) nx.push(k); }); nx.forEach((k) => (hop[k] = t)); fr = nx; }
      const X = (p) => 310 + p[0] * 14.5, Y = (p) => 185 - p[1] * 18; c.strokeStyle = COLORS[4]; c.setLineDash([4, 4]); c.beginPath(); c.ellipse(X(P[c0]), Y(P[c0]), v.rc * 14.5, v.rc * 18, 0, 0, 2 * PI); c.stroke(); c.setLineDash([]);
      P.forEach((p, k) => dot(c, X(p), Y(p), k === c0 ? 8 : 6, hop[k] < 0 ? css("--line") : k === c0 ? COLORS[1] : [COLORS[0], "#5b8def", "#84aaf5", "#a9c3f8", "#c4d6fb", "#d8e4fd"][Math.min(5, hop[k] - 1)]));
      const up = hop.slice(29).filter((h) => h > 0).length; o.innerHTML = `Upper bound T·r_c = <b>${(v.T * v.rc).toFixed(1)} Å</b>. Atoms seen in the same layer: ${hop.slice(0, 29).filter((h) => h > 0).length}; in the other layer: <b>${up}</b>.` + (up ? "" : " No edge connects the layers: they do not interact at all, whatever T is.");
    }
    redraw([cv], draw); draw();
  };

  W.harmonics = function (el) {
    const b = head(el, "Real spherical harmonics in the plane", "Polar plots of the angular functions cos(mφ) that appear for neighbours in the xy plane. Rotating the environment mixes the pair (m, −m) but keeps the length of the coefficient vector.");
    const s = sliders(b, [["l", "|m|", 0, 6, 1, 3], ["t", "rotate the environment (°)", 0, 180, 1, 20]], draw);
    const cv = canvas(b, 620, 260), o = out(b);
    function draw() {
      const v = s.get(), c = cv.ctx, t = v.t * PI / 180, ink = css("--ink"); c.clearRect(0, 0, 620, 260); const N = [0, 1, 2].map((k) => t + k * 2 * PI / 3), a = N.reduce((q, x) => q + Math.cos(v.l * x), 0), d = N.reduce((q, x) => q + Math.sin(v.l * x), 0);
      [0, 1].forEach((k) => { const cx = 130 + k * 210; c.lineWidth = 2; for (const sg of [1, -1]) { c.strokeStyle = sg > 0 ? COLORS[0] : COLORS[1]; c.beginPath(); let on = false; for (let i = 0; i <= 720; i++) { const f = i * PI / 360, y = k ? Math.sin(v.l * f) : Math.cos(v.l * f); if (y * sg < 0) { on = false; continue; } const r = 90 * Math.abs(y), px = cx + r * Math.cos(f), py = 125 - r * Math.sin(f); on ? c.lineTo(px, py) : c.moveTo(px, py); on = true; } c.stroke(); }
        N.forEach((x) => { c.strokeStyle = css("--muted"); c.lineWidth = 1; c.beginPath(); c.moveTo(cx, 125); c.lineTo(cx + 100 * Math.cos(x), 125 - 100 * Math.sin(x)); c.stroke(); dot(c, cx + 100 * Math.cos(x), 125 - 100 * Math.sin(x), 6, COLORS[2]); }); c.fillStyle = ink; c.font = "13px system-ui"; c.fillText((k ? "sin" : "cos") + "(" + v.l + "φ)", cx - 24, 252); });
      c.fillStyle = ink; c.font = "13px system-ui"; ["Σ cos(mφ) = " + a.toFixed(3), "Σ sin(mφ) = " + d.toFixed(3), "", "invariant: " + (a * a + d * d).toFixed(3)].forEach((q, i) => c.fillText(q, 465, 95 + 22 * i));
      o.innerHTML = `Three neighbours at 120° (a graphene atom). ${v.l % 3 ? "For this m the coefficients vanish by threefold symmetry: the environment has no such component until it is distorted." : "The coefficients change with rotation, but A₊² + A₋² does not: this is one component of the power spectrum."}`;
    }
    redraw([cv], draw); draw();
  };

  W.macelayers = function (el) {
    const b = head(el, "Body order, range and cost of message-passing designs", "Compare correlation order ν and number of layers T.");
    const s = sliders(b, [["nu", "correlation order ν", 1, 4, 1, 3], ["T", "layers T", 1, 6, 1, 2], ["rc", "cutoff (Å)", 3, 8, 0.1, 6]], draw), cv = canvas(b, 620, 230), o = out(b);
    const bo = (nu, T) => { let n = 1; for (let i = 0; i < T; i++) n = 1 + nu * n; return n; };
    function draw() {
      const v = s.get(), T = [1, 2, 3, 4, 5, 6]; plot(cv, { xlim: [0.8, 6.2], ylim: [1, 6000], logy: true, xlabel: "number of layers T", ylabel: "maximal body order", vlines: [{ x: v.T }], series: [1, 2, 3, 4].map((k) => ({ x: T, y: T.map((t) => bo(k, t)), label: "ν = " + k, width: k === v.nu ? 4 : 1.5 })) });
      o.innerHTML = `Maximal body order (linear updates): <b>${bo(v.nu, v.T)}</b> · receptive field <b>${(v.T * v.rc).toFixed(1)} Å</b> · ghost atoms for a 40 Å bulk domain: ${(((40 + 2 * v.T * v.rc) / 40) ** 3 - 1).toFixed(1)}× the real atoms. MACE: ν = 3, T = 2. NequIP: ν = 1, T = 4–6.`;
    }
    redraw([cv], draw); draw();
  };

  W.curl = function (el) {
    const b = head(el, "A force field that is not a gradient", "One particle in a harmonic well with an extra rotational force c(−y, x). The energy should stay constant.");
    const s = sliders(b, [["c", "rotational part c / k (%)", -10, 10, 0.1, 1], ["n", "number of periods", 5, 60, 1, 30]], draw), c1 = canvas(b, 620, 240), c2 = canvas(b, 620, 190), o = out(b);
    function draw() {
      const v = s.get(), c = v.c / 100, dt = 0.05, N = Math.round(v.n * 2 * PI / dt); let x = 1, y = 0, u = 0, w = 0.6; const X = [], Y = [], E = [], T = []; let fx = -x - c * y, fy = -y + c * x;
      for (let i = 0; i < N; i++) { u += dt / 2 * fx; w += dt / 2 * fy; x += dt * u; y += dt * w; fx = -x - c * y; fy = -y + c * x; u += dt / 2 * fx; w += dt / 2 * fy; if (i % 3 === 0) { X.push(x); Y.push(y); E.push((u * u + w * w + x * x + y * y) / 2 / 0.68); T.push(i * dt / 2 / PI); } }
      const m = Math.max(1.2, ...X.map(Math.abs)) * 1.05; plot(c1, { xlim: [-2.4 * m, 2.4 * m], ylim: [-m, m], xlabel: "x", ylabel: "y", series: [{ x: X, y: Y, width: 1 }] });
      plot(c2, { xlim: [0, v.n], ylim: [0, Math.max(1.5, ...E) * 1.05], xlabel: "time (periods)", ylabel: "energy / initial", hlines: [{ y: 1 }], series: [{ x: T, y: E, color: COLORS[1] }] });
      o.innerHTML = `Energy after ${v.n} periods: <b>${E[E.length - 1].toFixed(3)}</b> times the initial value. Reversing the sign of c cools instead of heating, for this sense of rotation.`;
    }
    redraw([c1, c2], draw); draw();
  };

  W.dispersion = function (el) {
    const b = head(el, "Dispersion between two sheets and the cutoff", "Energy per atom of a sheet above another sheet: Morse-like repulsion plus −πC₆n/2z⁴, with and without a cutoff.");
    const s = sliders(b, [["rc", "model cutoff (Å)", 4, 12, 0.1, 6], ["C6", "C₆ (eV Å⁶)", 5, 40, 0.5, 15.5]], draw), cv = canvas(b, 620, 280), o = out(b);
    function draw() {
      const v = s.get(), n = 0.382, A = PI * v.C6 * n / 2, B = A * 4 / 3.4 ** 5 / 3.3 * Math.exp(3.3 * 3.4), z = linspace(2.9, 9, 300), full = (q) => 1000 * (B * Math.exp(-3.3 * q) - A / q ** 4), cut = (q) => 1000 * (B * Math.exp(-3.3 * q) - (q < v.rc ? A * (1 / q ** 4 - 1 / v.rc ** 4) : 0));
      const mn = (f) => z.reduce((p, q) => (f(q) < f(p) ? q : p), z[0]), a = mn(full), c = mn(cut); plot(cv, { xlim: [2.9, 9], ylim: [full(a) * 1.25, 30], xlabel: "interlayer distance z (Å)", ylabel: "energy (meV/atom)", vlines: [{ x: v.rc, label: "r_c" }], hlines: [{ y: 0 }], series: [{ x: z, y: z.map(full), label: "full" }, { x: z, y: z.map(cut), label: "with cutoff" }] });
      o.innerHTML = `Minimum: full <b>${full(a).toFixed(1)} meV/atom at ${a.toFixed(2)} Å</b>; with cutoff <b>${cut(c).toFixed(1)} meV/atom at ${c.toFixed(2)} Å</b>. Lost dispersion at 3.4 Å: (z/r_c)⁴ = ${(100 * (3.4 / v.rc) ** 4).toFixed(0)} %.`;
    }
    redraw([cv], draw); draw();
  };

  W.loto = function (el) {
    const b = head(el, "LO–TO splitting in three and two dimensions", "Long-wavelength optical phonons of a polar crystal. A short-range potential gives the TO curve for both.");
    const s = sliders(b, [["w", "ω_TO (THz)", 5, 45, 0.5, 41], ["d", "splitting strength (THz)", 0, 20, 0.1, 9], ["r", "2D screening length r_eff (Å)", 1, 60, 1, 8]], draw), cv = canvas(b, 620, 270), o = out(b);
    function draw() {
      const v = s.get(), q = linspace(0, 0.3, 200), W2 = 2 * v.w * v.d + v.d ** 2; plot(cv, { xlim: [0, 0.3], ylim: [v.w - 2, v.w + v.d + 3], xlabel: "q (1/Å)", ylabel: "frequency (THz)", series: [{ x: q, y: q.map(() => v.w), label: "TO", color: COLORS[0] }, { x: q, y: q.map(() => v.w + v.d), label: "LO, 3D bulk", color: COLORS[1] }, { x: q, y: q.map((k) => Math.sqrt(v.w ** 2 + W2 * v.r * k / (1 + v.r * k))), label: "LO, monolayer", color: COLORS[2] }] });
      o.innerHTML = `In 3D the splitting at Γ is <b>${v.d.toFixed(1)} THz</b>; in 2D it is <b>0</b> at Γ, with slope ${(W2 * v.r / 2 / v.w).toFixed(0)} THz·Å, saturating for q ≫ 1/r_eff = ${(1 / v.r).toFixed(3)} Å⁻¹.`;
    }
    redraw([cv], draw); draw();
  };

  W.dopt = function (el) {
    const b = head(el, "Extrapolation grade of a polynomial model", "Active set: m points chosen by MaxVol from the training interval. The grade γ is at most 1 inside and explodes outside.");
    const s = sliders(b, [["m", "number of coefficients m", 2, 9, 1, 5], ["x", "new environment x", -2, 2, 0.01, 1.3]], draw), cv = canvas(b, 620, 260), o = out(b);
    function draw() {
      const v = s.get(), m = v.m, tr = linspace(-1, 1, 201), row = (x) => Array.from({ length: m }, (_, k) => x ** k); let id = Array.from({ length: m }, (_, k) => 60 + 9 * k);
      const g = (x) => { const A = id.map((i) => row(tr[i])), At = row(0).map((_, k) => A.map((r) => r[k])); return solve(At, row(x)); };
      for (let it = 0; it < 80; it++) { let best = 1.001, bi = -1, bk = 0; tr.forEach((x, i) => g(x).forEach((q, k) => { if (Math.abs(q) > best) { best = Math.abs(q); bi = i; bk = k; } })); if (bi < 0) break; id[bk] = bi; }
      const x = linspace(-2, 2, 300), G = (q) => Math.max(...g(q).map(Math.abs)), gx = G(v.x); plot(cv, { xlim: [-2, 2], ylim: [0.3, 1e4], logy: true, xlabel: "environment coordinate x (training data between −1 and 1)", ylabel: "grade γ", vlines: [{ x: -1 }, { x: 1 }, { x: v.x, color: COLORS[1], label: "new" }], hlines: [{ y: 2, label: "stop MD" }], series: [{ x, y: x.map(G) }, { x: id.map((i) => tr[i]), y: id.map(() => 0.45), points: true, r: 5, color: COLORS[2] }] });
      o.innerHTML = `γ(${v.x.toFixed(2)}) = <b>${gx.toFixed(2)}</b>: ${gx <= 1.01 ? "interpolation" : gx < 2 ? "mild extrapolation, acceptable" : "extrapolation: label this structure with DFT"}. Green points: the active set.`;
    }
    redraw([cv], draw); draw();
  };

  W.mdlive = function (el) {
    const b = head(el, "Live molecular dynamics in two dimensions", "Atoms with a Lennard-Jones potential and a velocity-Verlet integrator. Change the temperature, switch the smooth cutoff off, or use a time step that is too long, and watch the total energy.");
    const s = sliders(b, [["T", "thermostat temperature (ε/k_B)", 0.05, 1.2, 0.01, 0.25], ["dt", "time step (reduced units)", 0.002, 0.03, 0.001, 0.005], ["rc", "cutoff (σ)", 1.3, 3, 0.05, 2.5]], () => reset(false));
    const row = document.createElement("div"); row.innerHTML = '<button class="btn small" data-a="run">Pause</button> <button class="btn ghost small" data-a="nve">Thermostat: on</button> <button class="btn ghost small" data-a="cut">Cutoff: smooth</button> <button class="btn ghost small" data-a="re">Restart</button>'; b.appendChild(row);
    const c1 = canvas(b, 620, 300), c2 = canvas(b, 620, 170), o = out(b); let P, V, F, L, H, run = !matchMedia("(prefers-reduced-motion: reduce)").matches, th = true, smooth = true, vis = false, Ep = 0, log = [], t = 0; const N = 96; row.querySelector("[data-a=run]").textContent = run ? "Pause" : "Run";
    function force() { const v = s.get(), rc = v.rc, s6 = rc ** -6, v0 = 4 * (s6 * s6 - s6), d0 = 4 * (-12 * s6 * s6 + 6 * s6) / rc; F = P.map(() => [0, 0]); Ep = 0; for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { let x = P[j][0] - P[i][0], y = P[j][1] - P[i][1]; x -= L * Math.round(x / L); y -= H * Math.round(y / H); const r2 = Math.max(0.49, x * x + y * y); if (r2 > rc * rc) continue; const r = Math.sqrt(r2), k = r2 ** -3; let e = 4 * (k * k - k), d = 4 * (-12 * k * k + 6 * k) / r; if (smooth) { e -= v0 + d0 * (r - rc); d -= d0; } Ep += e; F[i][0] += d * x / r; F[i][1] += d * y / r; F[j][0] -= d * x / r; F[j][1] -= d * y / r; } }
    function reset(full = true) { if (full || !P) { const a = 1.13; L = 12 * a * 1.5; H = 8 * a * Math.sqrt(3) / 2 * 1.12; P = []; for (let j = 0; j < 8; j++) for (let i = 0; i < 12; i++) P.push([(i + (j % 2) / 2) * a + 3, j * a * Math.sqrt(3) / 2 + 0.6]); const T = s.get().T; V = P.map(() => [0, 1].map(() => Math.sqrt(2 * T) * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * PI * Math.random()))); } force(); log = []; t = 0; draw(); }
    function step() { const v = s.get(), dt = v.dt; for (let q = 0; q < 6; q++) { V.forEach((u, i) => { u[0] += dt / 2 * F[i][0]; u[1] += dt / 2 * F[i][1]; P[i][0] += dt * u[0]; P[i][1] += dt * u[1]; }); force(); V.forEach((u, i) => { u[0] += dt / 2 * F[i][0]; u[1] += dt / 2 * F[i][1]; }); if (th) { const K = V.reduce((a, u) => a + u[0] ** 2 + u[1] ** 2, 0) / 2 / N, l = Math.sqrt(1 + 0.02 * (v.T / Math.max(K, 1e-6) - 1)); V.forEach((u) => { u[0] *= l; u[1] *= l; }); } t += dt; } const K = V.reduce((a, u) => a + u[0] ** 2 + u[1] ** 2, 0) / 2; log.push([t, (Ep + K) / N, K / N]); if (log.length > 400) log.shift(); if (!isFinite(K) || K / N > 1e4) { o.innerHTML = "<b>The simulation exploded.</b> The time step is too long for the stiff repulsive wall. Restart with a smaller one."; run = false; row.querySelector("[data-a=run]").textContent = "Run"; } }
    function draw() { const c = c1.ctx; c.clearRect(0, 0, 620, 300); const k = Math.min(600 / L, 290 / H), ox = (620 - k * L) / 2, oy = (300 - k * H) / 2; c.strokeStyle = css("--line"); c.strokeRect(ox, oy, k * L, k * H); P.forEach((p, i) => { const sp = Math.min(1, Math.hypot(...V[i]) / 2.2); dot(c, ox + k * (((p[0] % L) + L) % L), oy + k * (((p[1] % H) + H) % H), 0.48 * k, `hsl(${220 - 210 * sp},70%,52%)`); });
      if (log.length > 2) { const x = log.map((q) => q[0]), E = log.map((q) => q[1]), T = log.map((q) => q[2]), lo = Math.min(...E), hi = Math.max(...E), pd = Math.max(0.02, (hi - lo) * 0.3); plot(c2, { xlim: [x[0], x[x.length - 1]], ylim: [lo - pd, hi + pd], xlabel: "time", ylabel: "total energy / atom", series: [{ x, y: E, color: COLORS[1] }] }); if (run || !o.innerHTML) o.innerHTML = `T = <b>${T[T.length - 1].toFixed(2)}</b> · energy per atom ${E[E.length - 1].toFixed(4)} · ${th ? "thermostat on (energy is not conserved)" : "NVE: range of the total energy in this window <b>" + (hi - lo).toExponential(1) + "</b>"}`; } }
    row.addEventListener("click", (e) => { const a = e.target.dataset.a; if (a === "run") { run = !run; e.target.textContent = run ? "Pause" : "Run"; } if (a === "nve") { th = !th; e.target.textContent = "Thermostat: " + (th ? "on" : "off (NVE)"); log = []; } if (a === "cut") { smooth = !smooth; e.target.textContent = "Cutoff: " + (smooth ? "smooth" : "abrupt"); force(); log = []; } if (a === "re") { o.innerHTML = ""; reset(); run = true; row.querySelector("[data-a=run]").textContent = "Pause"; } });
    new IntersectionObserver((e) => { vis = e[0].isIntersecting; }).observe(el); reset(); redraw([c1, c2], draw); (function loop() { if (vis && run) { step(); draw(); } requestAnimationFrame(loop); })();
  };

  W.zaphonon = function (el) {
    const b = head(el, "The flexural phonon of a sheet under strain", "ρω² = σq² + κ_b q⁴. A lattice constant that is wrong by 0.1 % is enough to create imaginary modes (drawn as negative).");
    const s = sliders(b, [["k", "bending rigidity κ_b (eV)", 0.1, 12, 0.1, 1.5], ["e", "biaxial strain (%)", -0.5, 0.5, 0.01, -0.1], ["B", "2D bulk modulus (N/m)", 10, 220, 1, 200], ["m", "mass density (amu/Å²)", 1, 30, 0.1, 4.6]], draw), cv = canvas(b, 620, 280), o = out(b);
    function draw() {
      const v = s.get(), sg = 2 * v.B / 16.022 * v.e / 100, q = linspace(0, 0.5, 400), w = (k, S) => { const x = (S * k * k + v.k * k ** 4) / v.m; return Math.sign(x) * Math.sqrt(Math.abs(x)) * 15.633; }, y = q.map((k) => w(k, sg));
      plot(cv, { xlim: [0, 0.5], ylim: [Math.min(-0.3, ...y) * 1.2, Math.max(...y) * 1.05], xlabel: "q (1/Å)", ylabel: "frequency (THz)", hlines: [{ y: 0 }], series: [{ x: q, y, label: "strained" }, { x: q, y: q.map((k) => w(k, 0)), label: "relaxed (q²)", dash: [5, 4] }] });
      const qc = sg < 0 ? Math.sqrt(-sg / v.k) : 0; o.innerHTML = `Stress ${(sg * 16.022).toFixed(2)} N/m. ` + (qc ? `<b>Imaginary for q < ${qc.toFixed(3)} Å⁻¹</b> (wavelengths above ${(2 * PI / qc).toFixed(0)} Å): the sheet wants to buckle.` : sg > 0 ? `Tension: linear at small q with velocity ${(Math.sqrt(sg / v.m) * 15.633 * 2 * PI / 10).toFixed(2)} km/s.` : "Relaxed: purely quadratic.");
    }
    redraw([cv], draw); draw();
  };

  W.moire = function (el) {
    const b = head(el, "Moiré patterns", "Two honeycomb layers. Each point of the pattern looks locally like an aligned bilayer with some shift: this is why small shifted cells are good training data.");
    const s = sliders(b, [["t", "twist angle (°)", 1, 30, 0.1, 6], ["d", "lattice mismatch (%)", 0, 10, 0.1, 0], ["a", "lattice constant (Å)", 2.4, 3.6, 0.01, 2.46]], draw), cv = canvas(b, 620, 330), o = out(b);
    function draw() {
      const v = s.get(), c = cv.ctx, k = 7; c.clearRect(0, 0, 620, 330); const lay = (a, t, col) => { c.fillStyle = col; const ct = Math.cos(t), st = Math.sin(t), M = Math.ceil(70 / a); for (let i = -M; i <= M; i++) for (let j = -M; j <= M; j++) for (const u of [0, 1]) { const x = a * (i + j / 2 + u / 2), y = a * (j * Math.sqrt(3) / 2 + u / (2 * Math.sqrt(3))), X = 310 + k * (ct * x - st * y), Y = 165 - k * (st * x + ct * y); if (X > -3 && X < 623 && Y > -3 && Y < 333) { c.beginPath(); c.arc(X, Y, 2.1, 0, 2 * PI); c.fill(); } } };
      c.globalAlpha = 0.75; lay(v.a, 0, COLORS[0]); lay(v.a * (1 + v.d / 100), v.t * PI / 180, COLORS[1]); c.globalAlpha = 1;
      const d = v.d / 100, L = (1 + d) * v.a / Math.sqrt(2 * (1 + d) * (1 - Math.cos(v.t * PI / 180)) + d * d), n = 2 * (L / v.a) ** 2 + 2 * (L / v.a / (1 + d)) ** 2; o.innerHTML = `Moiré period <b>${L.toFixed(1)} Å</b>, about <b>${Math.round(n).toLocaleString()}</b> atoms per cell (graphene-like bilayer; 1.5 times more for MX₂).`;
    }
    redraw([cv], draw); draw();
  };

  W.picker = function (el) {
    const b = head(el, "Which potential should I use?", "Answer five questions. The advice follows the rules of Modules 15–22; it is a starting point, not a law.");
    const Q = [["dim", "System", ["3D bulk", "single layer", "multilayer or moiré", "layer on a metal or substrate", "molecules / liquid"]], ["n", "Atoms in the simulation", ["below 1 000", "1 000 – 50 000", "above 50 000"]], ["p", "Main property", ["relaxation, stability", "phonons, elasticity", "thermal conductivity", "long MD, diffusion, phase transitions", "fracture, defects, edges"]], ["x", "Special physics", ["none", "spins matter", "ions, dipoles or fields", "electronic structure wanted"]], ["d", "DFT calculations you can afford", ["none", "about 50", "about 500", "several thousand"]]];
    const f = document.createElement("div"); f.className = "w-sliders"; f.innerHTML = Q.map(([k, l, o]) => `<div class="w-row" style="grid-template-columns:minmax(150px,240px) 1fr"><label class="w-lab" for="pk-${k}">${l}</label><select id="pk-${k}" data-k="${k}" style="padding:6px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);font:inherit;max-width:100%">${o.map((t, i) => `<option value="${i}">${t}</option>`).join("")}</select></div>`).join(""); b.appendChild(f); const o = out(b);
    function go() {
      const v = {}; f.querySelectorAll("select").forEach((q) => (v[q.dataset.k] = +q.value)); let a = [], w = [];
      if (v.x === 3) a.push("<b>Machine-learned Hamiltonian</b> (DeepH-E3, HamGNN, MACE-H, DeePTB) on geometries from an interatomic potential (Module 17)");
      if (v.x === 1) a.push("<b>Spin-dependent potential</b>: magnetic MTP, magnetic ACE, SpinGNN, DeepSPIN, HotPP-Spin (Module 17)");
      if (v.x === 2) a.push("<b>Long-range model</b>: any architecture + latent Ewald summation, 4G-HDNNP, or qNEP (Module 16)");
      const big = v.n === 2 || v.p === 2 && v.n > 0;
      if (v.d === 0) a.push(v.dim === 4 ? "<b>Universal molecular model</b>: MACE-OFF, UMA (omol), AIMNet2, ANI" : big ? "<b>Fast universal model</b>: NEP89, GRACE-1L" : "<b>Conservative universal model</b>: eSEN/UMA, MACE-MPA or MACE-MH, SevenNet, MatterSim, GRACE-2L, ORB-v3 (conservative)");
      else if (v.d === 1) a.push("<b>Fine-tune a universal model</b> (MACE, SevenNet, GRACE, UMA)" + (big ? ", then distil it: label thousands of structures with it and train NEP or ACE on them" : ""));
      else if (big) a.push(v.p === 2 ? "<b>NEP</b> (GPUMD, HNEMD) or <b>MTP</b>" : "<b>NEP</b>, <b>ACE</b>, <b>DeePMD</b> or <b>Allegro</b>: strictly local and fast");
      else a.push(v.p === 1 ? "<b>Fine-tuned MACE or NequIP</b>, <b>MTP</b>, or <b>GAP</b>: data-efficient and smooth" : "<b>MACE/NequIP</b> (accuracy) or <b>MTP/ACE</b> (speed)");
      if (v.dim === 1) w.push("Relax the cell with the potential itself and check the ZA branch; add rippled cells to the data (Module 21)."); if (v.dim === 2) w.push("Cutoff of 7 Å or more, or an explicit dispersion term; train on shifted bilayers at several distances (Modules 16, 21)."); if (v.dim === 3) w.push("Include separation curves, several registries and strained contact cells; dispersion on."); if (v.dim === 0 && v.x === 2) w.push("Add the non-analytic correction for LO phonons."); if (v.p === 2) w.push("Use the many-body heat current and state the thickness convention in 2D (Module 19)."); if (v.p === 4) w.push("Add defect, edge and large-strain structures; use active learning (Module 18)."); if (v.d === 0) w.push("Validate against at least 10 DFT calculations before you trust any result."); if (v.x === 1) w.push("Ordinary universal models return one energy per geometry and cannot separate FM from AFM.");
      o.innerHTML = "<ol style='margin:4px 0 8px;padding-left:20px'>" + a.map((q) => `<li>${q}</li>`).join("") + "</ol><div class='muted small'>" + w.join(" ") + "</div>";
    }
    f.addEventListener("change", go); go();
  };
})();
