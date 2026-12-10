"use strict";
// Page structure: router (#/, #/harita, #/sonuclar, #/yontem, #/hakkinda), landing, results, method, about.
// Uses the globals of app.js ($, T, LANG, META, fmt, num, pct, modelName, TILE_BY_ID, ...).

const ROUTES = { "": "home", harita: "map", sonuclar: "results", yontem: "method", hakkinda: "about" };
const SLUG = { home: "", map: "harita", results: "sonuclar", method: "yontem", about: "hakkinda" };
const HERO_TILE = "turkey-earthquake_00000918", ALIGN_TILE = "turkey-earthquake_00000091", SPLIT_REGION = "gaziantep";
const MC = { d1: "#8796a6", d4: "#cdb27e", d3_frozen: "#2e74bf", d3_full: "#4aa3ff" };   // model colours, fixed order
let RES = null, currentRoute = null, rendered = {}, observers = [];

const routeFromHash = () => ROUTES[location.hash.replace(/^#\/?/, "")] ?? "home";
window.showRoute = (name) => {
  // switch at once (the tour drives the map right after this call), then keep the address in step
  applyRoute(name);
  if (name === "map" && typeof META !== "undefined" && META) ensureMapView();
  if (routeFromHash() !== name) history.pushState(null, "", `#/${SLUG[name]}`);
};
window.addEventListener("hashchange", () => applyRoute(routeFromHash()));
applyRoute(routeFromHash());           // synchronously, so the map container has its size when the map is built

function applyRoute(name) {
  const prev = currentRoute;
  currentRoute = name;
  for (const r of ["home", "map", "results", "method", "about"]) $(`view-${r}`).hidden = r !== name;
  document.querySelectorAll(".nav a").forEach((a) => {
    if (a.dataset.route === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  READY.then(() => {
    document.title = `${T.pageTitles[name]} · ${T.pageTitle}`;
    if (name !== "map" && typeof tourIdx !== "undefined" && tourIdx >= 0) exitTour();
    if (name === "map") ensureMapView();
    else renderPage(name);
    if (prev !== name && name !== "map") $(`view-${name}`).scrollTop = 0;
  });
}

window.onLangChange = () => {
  rendered = {};
  document.title = `${T.pageTitles[currentRoute]} · ${T.pageTitle}`;
  if (currentRoute !== "map") renderPage(currentRoute);
};

async function renderPage(name) {
  if (rendered[name]) return;
  rendered[name] = true;
  if (name === "home") return renderHome();
  if (!RES) RES = await (await fetch("/api/results")).json();
  if (name === "results") renderResults();
  if (name === "method") renderMethod();
  if (name === "about") renderAbout();
}

// ---------------------------------------------------------------- small helpers
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const P = (x, d) => (x === null || x === undefined ? "–" : (LANG === "tr" ? `%${num(x * 100, d ?? (x < 0.1 ? 1 : 0))}` : `${num(x * 100, d ?? (x < 0.1 ? 1 : 0))}%`));
const sci = (p) => {
  if (p >= 0.01) return num(p, 2);
  const e = Math.floor(Math.log10(p)), m = p / 10 ** e;
  const sup = String(e).replace(/-/g, "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
  return `${num(m, 0)} × 10${sup}`;
};
function tip(html, e) {
  const el = $("ctip");
  el.innerHTML = html; el.hidden = false;
  const w = el.offsetWidth, h = el.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  el.style.left = `${x}px`; el.style.top = `${y}px`;
}
const untip = () => { $("ctip").hidden = true; };
function mount(el, draw) {
  const ro = new ResizeObserver(() => { if (el.clientWidth) draw(el, el.clientWidth, el.clientHeight); });
  ro.observe(el); observers.push(ro);
}
function resetObservers() { observers.forEach((o) => o.disconnect()); observers = []; }
const svg = (w, h, body) => `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="presentation">${body}</svg>`;
const ticksPct = (max, n) => { const step = max / n; return Array.from({ length: n + 1 }, (_, i) => i * step); };
function overlayWithFallback(img, model, tile) {
  // the model layer exists once the model has run on the tile (the demo runs the tour tiles at start-up)
  let tried = false;
  img.onerror = async () => {
    if (tried) { img.hidden = true; return; }
    tried = true;
    try { await fetch(`/api/predict/${model}/${tile}`, { method: "POST" }); img.src = `/api/overlay/${model}/${tile}/buildings.png?r=1`; }
    catch (e) { img.hidden = true; }
  };
  img.hidden = false;
  img.src = `/api/overlay/${model}/${tile}/buildings.png`;
}

// ---------------------------------------------------------------- landing
let heroBound = false;
async function renderHome() {
  if (!RES) RES = await (await fetch("/api/results")).json();
  const scenes = new Set(META.tiles.map((t) => t.scene)).size;
  const m = Object.fromEntries((RES.models || []).map((x) => [x.key, x]));
  const cap = RES.capacity;
  const figs = [
    [`${fmt(META.tiles.length)}`, T.figTiles(scenes, REGIONS.length)],
    m.d1 && m.d3_full ? [`<s>${P(m.d1.fa, 1)}</s> → <em>${P(m.d3_full.fa, 1)}</em>`, T.figFa] : null,
    cap ? [`<em>${fmt(cap.k200_full["500"])}</em> / 500`, T.figCap(fmt(cap.zero_shot["500"]))] : null,
    cap ? [fmt(cap.buildings), T.figTest(fmt(cap.destroyed_total))] : null,
  ].filter(Boolean);
  $("home-figs").innerHTML = figs.map(([b, s]) => `<div class="fig"><b>${b}</b><span>${s}</span></div>`).join("");
  regionChips($("home-regions"), (key) => { showRoute("map"); READY.then(() => setTimeout(() => goRegion(key), 60)); });
  const t = TILE_BY_ID.get(HERO_TILE);
  if (t) $("hero-cap").textContent = T.heroCap(t.number, num(t.off_nadir, 1), day(t.date));
  $("hero-tag").textContent = t ? T.afterOn(day(t.date)) : T.after;
  if (heroBound) return;
  heroBound = true;
  $("hero-pre").src = `/api/image/${HERO_TILE}/pre.jpg`;
  $("hero-post").src = `/api/image/${HERO_TILE}/post.jpg`;
  const setHeroSplit = (v) => { $("hero-after").style.clipPath = `inset(0 0 0 ${v}%)`; $("hero-divider").style.left = `${v}%`; };
  $("hero-split").addEventListener("input", (e) => setHeroSplit(e.target.value));
  const setLayer = (k) => {
    document.querySelectorAll("[data-hero]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.hero === k)));
    const ov = $("hero-ov");
    ov.style.opacity = 0.62;
    if (k === "none") { ov.hidden = true; return; }
    if (k === "ref") { ov.onerror = null; ov.hidden = false; ov.src = `/api/reference/${HERO_TILE}.png`; return; }
    overlayWithFallback(ov, k === "ft" ? "d3_turkey_k200_full" : "d1_xbd_zero_shot", HERO_TILE);
  };
  document.querySelectorAll("[data-hero]").forEach((b) => b.addEventListener("click", () => setLayer(b.dataset.hero)));
  setLayer(META.models.includes("d3_turkey_k200_full") ? "ft" : "ref");
  $("home-tour").addEventListener("click", () => { showRoute("map"); READY.then(() => setTimeout(() => goTour(0), 120)); });
  // one movement on arrival: the divider sweeps across once, so the before/after reads at a glance
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const t0 = performance.now();
    const step = (now) => {
      const k = Math.min(1, (now - t0) / 1600), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;
      const v = 82 - 50 * e; setHeroSplit(v); $("hero-split").value = v;
      if (k < 1) requestAnimationFrame(step);
    };
    setHeroSplit(82); setTimeout(() => requestAnimationFrame(step), 450);
  } else setHeroSplit(32);
}

// ---------------------------------------------------------------- results
function renderResults() {
  resetObservers();
  const R = RES, root = $("results-root");
  const sections = [["models", R.models], ["k", R.k_curve], ["scenes", R.scenes], ["team", R.capacity], ["align", R.alignment], ["size", R.size], ["gradcam", R.gradcam]];
  const cap = R.capacity;
  root.innerHTML = `<header class="page-head"><h1>${T.resTitle}</h1><p>${T.resLede}</p><p class="page-note">${T.resNote}</p></header>
    <nav class="toc" aria-label="${T.resTitle}">${sections.filter(([, d]) => d).map(([k]) => `<button type="button" class="chip-btn" data-goto="res-${k}">${T.toc[k]}</button>`).join("")}</nav>
    ${R.models ? `<section class="sec" id="res-models"><h2>${T.s1Title}</h2><p class="why">${T.s1Why}</p>
      <div class="chart" id="c-models"></div>
      <div class="stats" id="s-models"></div>
      <p class="src">${T.source("results/d3_finetune/summary.csv, results/d4_minor_intact/comparison.json, results/calibration/summary.json, results/rule_baseline/results.json")}</p></section>` : ""}
    ${R.k_curve ? `<section class="sec" id="res-k"><h2>${T.s2Title}</h2><p class="why">${T.s2Why}</p>
      <div class="grid2"><div class="panel-chart"><h3>${T.mFa}</h3><p class="sub">${T.lowerBetter}</p><div class="chart" id="c-k-fa" style="height:260px"></div></div>
      <div class="panel-chart"><h3>${T.mRecall}</h3><p class="sub">${T.higherBetter}</p><div class="chart" id="c-k-rec" style="height:260px"></div></div></div>
      <div class="legend-row"><span><i style="background:${MC.d3_full}"></i>${T.modeFull}</span><span><i style="background:${MC.d3_frozen}"></i>${T.modeFrozen}</span></div>
      <p class="src">${T.source("results/d3_finetune/summary.csv")}</p></section>` : ""}
    ${R.scenes ? `<section class="sec" id="res-scenes"><h2>${T.s3Title}</h2><p class="why">${T.s3Why}</p>
      <div class="chart" id="c-scenes"></div>
      <div class="legend-row"><span><i class="dot" style="background:${MC.d1}"></i>${T.zeroShort}</span><span><i class="dot" style="background:${MC.d3_full}"></i>${T.ftShort}</span></div>
      <p class="src">${T.source("results/d3_finetune/per_scene.csv, results/scene_conditions/scenes.csv")}</p></section>` : ""}
    ${cap ? `<section class="sec" id="res-team"><h2>${T.s4Title(fmt(500), fmt(cap.k200_full["500"]), fmt(cap.zero_shot["500"]))}</h2><p class="why">${T.s4Why}</p>
      <div class="grid2"><div class="panel-chart"><h3>${T.capChart}</h3><div class="chart" id="c-cap" style="height:300px"></div>
        <label class="cap-slider"><span id="cap-out"></span><input type="range" id="cap-n2" min="50" max="2000" step="50" value="500"></label></div>
      ${R.review ? `<div class="panel-chart"><h3>${T.reviewChart}</h3><div class="chart" id="c-review" style="height:300px"></div><p class="sub" style="margin-top:10px">${T.reviewNote}</p></div>` : ""}</div>
      <div class="legend-row"><span><i style="background:${MC.d3_full}"></i>${T.mName.d3_full}</span><span><i style="background:${MC.d3_frozen}"></i>${T.mName.d3_frozen}</span><span><i style="background:${MC.d1}"></i>${T.mName.d1}</span><span><i style="background:repeating-linear-gradient(90deg,#74889b 0 4px,transparent 4px 7px)"></i>${T.random}</span></div>
      <p class="src">${T.source("results/operational/capacity.json, review.json")}</p></section>` : ""}
    ${R.alignment ? `<section class="sec" id="res-align"><h2>${T.s5Title}</h2>
      <div class="grid2"><div class="panel-chart"><h3>${T.alignChart}</h3><div class="chart" id="c-align"></div><p class="sub" id="align-note" style="margin-top:8px"></p></div>
      ${R.rules ? `<div class="panel-chart"><h3>${T.rulesChart}</h3><div class="chart" id="c-rules"></div></div>` : ""}</div>
      <p class="src">${T.source("results/alignment_ablation/bootstrap.json, results/rule_baseline/results.json")}</p></section>` : ""}
    ${R.size ? `<section class="sec" id="res-size"><h2>${T.s6Title}</h2><p class="why">${T.s6Why}</p>
      <div class="chart" id="c-size" style="height:280px"></div><div class="legend-row" id="size-legend"></div>
      <p class="src">${T.source("results/operational/size.json")}</p></section>` : ""}
    ${R.gradcam ? `<section class="sec" id="res-gradcam"><h2>${T.s7Title}</h2><p class="why">${T.s7Why}</p>
      <div class="grid2" style="align-items:start"><img class="figure-img" src="/api/figure/gradcam.png" alt="${esc(T.gcFig)}" loading="lazy" onerror="this.hidden=true">
      <div><div class="stats" id="s-gc" style="margin-top:0"></div><p class="sub" style="margin-top:12px">${T.gcFig}</p><p style="margin-top:10px"><b>${T.gcNote}</b></p></div></div>
      <p class="src">${T.source("results/explain/offsets.json, results/figures/fig16_gradcam.png")}</p></section>` : ""}`;

  root.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () =>
    $(b.dataset.goto).scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" })));
  if (R.models) chartModels();
  if (R.k_curve) { chartK("c-k-fa", "fa"); chartK("c-k-rec", "recall"); }
  if (R.scenes) chartScenes();
  if (cap) chartCapacity();
  if (R.review) chartReview();
  if (R.alignment) chartAlign();
  if (R.rules) chartRules();
  if (R.size) chartSize();
  if (R.gradcam) statsGradcam();
}

function chartModels() {
  // one row per model, one column per measure: bar, ± 1 sd whisker and the value
  const rows = RES.models, cols = [["fa", "fa_sd", T.mFa, T.lowerBetter], ["recall", "recall_sd", T.mRecall, T.higherBetter], ["f1", "f1_sd", T.mF1, T.higherBetter]];
  const max = Object.fromEntries(cols.map(([k, sd]) => [k, Math.max(...rows.map((r) => (r[k] || 0) + (r[sd] || 0))) * 1.08]));
  $("c-models").innerHTML = `<div class="mtable" style="--cols:${cols.length}">
    <div></div>${cols.map(([, , h, s]) => `<div class="mh"><b>${h}</b><span>${s}</span></div>`).join("")}
    ${rows.map((r) => `<div class="ml"><i style="background:${MC[r.key]}"></i>${T.mName[r.key]}${r.draws > 1 ? `<span>${r.draws} ${LANG === "tr" ? "çekiliş" : "draws"}</span>` : ""}</div>
      ${cols.map(([k, sd]) => {
        const v = r[k] || 0, s = r[sd] || 0, w = (100 * v) / max[k];
        const lo = (100 * Math.max(0, v - s)) / max[k], hi = (100 * (v + s)) / max[k];
        return `<div class="mc" data-l="${esc(cols.find((c) => c[0] === k)[2])}" data-tip="${esc(`<b>${T.mName[r.key]}</b><br>${P(v, 1)}${s ? ` ± ${P(s, 1)}` : ""}`)}"><span class="mt"><span class="mf" style="width:${w}%;background:${MC[r.key]}"></span>${s ? `<span class="mw" style="left:${lo}%;width:${hi - lo}%"></span>` : ""}</span><b>${k === "f1" ? num(v, 3) : P(v, 1)}</b></div>`;
      }).join("")}`).join("")}</div>`;
  $("c-models").querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("pointermove", (e) => tip(el.dataset.tip, e)); el.addEventListener("pointerleave", untip);
  });
  const m = Object.fromEntries(RES.models.map((x) => [x.key, x])), st = [];
  if (RES.xbd_xview2 && m.d1 && m.d3_full) st.push([`${num(RES.xbd_xview2, 3)} → ${num(m.d1.xview2, 3)} → ${num(m.d3_full.xview2, 3)}`, T.statXview2(num(RES.xbd_xview2, 3), num(m.d1.xview2, 3), num(m.d3_full.xview2, 3))]);
  if (RES.roc_auc && RES.roc_auc.zero_shot) st.push([`${num(RES.roc_auc.zero_shot, 2)} → ${num(RES.roc_auc.k200_full, 2)}`, T.statAuc(num(RES.roc_auc.zero_shot, 2), num(RES.roc_auc.k200_full, 2))]);
  if (RES.rules) { const a = RES.rules.diff.recall, b = RES.rules.struct.recall; st.push([`${P(Math.min(a, b))}–${P(Math.max(a, b))}`, T.statRules(P(Math.min(a, b)), P(Math.max(a, b)))]); }
  $("s-models").innerHTML = st.map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");
}

function chartK(id, key) {
  const K = [0, 10, 50, 200], rows = RES.k_curve;
  const zero = rows.find((r) => r.k === 0);
  const series = ["frozen", "full"].map((mode) => ({ mode, col: mode === "full" ? MC.d3_full : MC.d3_frozen,
    pts: K.map((k) => (k === 0 ? zero : rows.find((r) => r.k === k && r.mode === mode))).filter(Boolean) }));
  const sdKey = `${key}_sd`;
  const max = key === "fa" ? Math.max(0.4, ...rows.map((r) => r.fa)) : 0.8;
  mount($(id), (el, W, H) => {
    const m = { l: 44, r: 16, t: 10, b: 34 };
    const x = (i) => m.l + (i / (K.length - 1)) * (W - m.l - m.r), y = (v) => H - m.b - (v / max) * (H - m.t - m.b);
    let g = `<g class="grid">${ticksPct(max, 4).map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end">${P(v, 0)}</text>`).join("")}</g>`;
    g += K.map((k, i) => `<text x="${x(i)}" y="${H - m.b + 18}" text-anchor="middle">${k}</text>`).join("");
    g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 2}" text-anchor="middle">${T.kAxis}</text>`;
    for (const s of series) {
      const up = s.pts.map((p, i) => `${x(i)},${y(Math.min(max, p[key] + (p[sdKey] || 0)))}`), dn = s.pts.map((p, i) => `${x(i)},${y(Math.max(0, p[key] - (p[sdKey] || 0)))}`).reverse();
      g += `<polygon points="${[...up, ...dn].join(" ")}" fill="${s.col}" opacity=".16"/>`;
      g += `<polyline points="${s.pts.map((p, i) => `${x(i)},${y(p[key])}`).join(" ")}" fill="none" stroke="${s.col}" stroke-width="2.5" stroke-linejoin="round"/>`;
      g += s.pts.map((p, i) => `<circle cx="${x(i)}" cy="${y(p[key])}" r="4" fill="${s.col}" stroke="var(--bg)" stroke-width="2"/>`).join("");
    }
    const last = series.find((s) => s.mode === "full").pts.at(-1);
    g += `<text class="lab" x="${x(K.length - 1) - 6}" y="${y(last[key]) - 10}" text-anchor="end">${P(last[key], 1)}</text>`;
    g += `<rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" class="hit"/>`;
    el.innerHTML = svg(W, H, g);
    el.querySelector(".hit").addEventListener("pointermove", (e) => {
      const r = el.getBoundingClientRect(), i = Math.max(0, Math.min(K.length - 1, Math.round(((e.clientX - r.left - m.l) / (W - m.l - m.r)) * (K.length - 1))));
      tip(`<b>k = ${K[i]}</b><br>` + series.map((s) => `${s.mode === "full" ? T.modeFull : T.modeFrozen}: ${P(s.pts[i][key], 1)}${s.pts[i][sdKey] ? ` ± ${P(s.pts[i][sdKey], 1)}` : ""}`).join("<br>"), e);
    });
    el.querySelector(".hit").addEventListener("pointerleave", untip);
  });
}

function chartScenes() {
  const rows = [...RES.scenes].sort((a, b) => a.off_nadir - b.off_nadir);
  const el = $("c-scenes"), rowH = 40;
  el.style.height = `${rows.length * rowH + 46}px`;
  const maxI = Math.max(...rows.map((r) => r.intact)), max = 0.9;
  const dayShort = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString(T.locale, { day: "numeric", month: "short" }) : "");
  mount(el, (el, W, H) => {
    const m = { l: W < 560 ? 120 : 170, r: 50, t: 8, b: 38 };
    const x = (v) => m.l + (v / max) * (W - m.l - m.r), rad = (n) => 4 + 9 * Math.sqrt(n / maxI);
    let g = `<g class="grid">${[0, 0.2, 0.4, 0.6, 0.8].map((v) => `<line x1="${x(v)}" x2="${x(v)}" y1="${m.t}" y2="${H - m.b}"/><text x="${x(v)}" y="${H - m.b + 18}" text-anchor="middle">${P(v, 0)}</text>`).join("")}</g>`;
    g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 2}" text-anchor="middle">${T.faAxis}</text>`;
    rows.forEach((r, i) => {
      const cy = m.t + i * rowH + rowH / 2, snowy = (r.snow || 0) >= 0.1;
      g += `<g class="row" data-i="${i}"><rect x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}" fill="transparent"/>
        <text class="lab" x="${m.l - 14}" y="${cy + 1}" text-anchor="end">${T.sceneLabel(num(r.off_nadir, 1), dayShort(r.date))}</text>
        ${snowy ? `<text x="${m.l - 14}" y="${cy + 15}" text-anchor="end" style="font-size:11.5px">${T.snowy}</text>` : ""}
        <line x1="${x(r.ft_fa)}" x2="${x(r.zero_fa)}" y1="${cy}" y2="${cy}" stroke="#3a5168" stroke-width="3" stroke-linecap="round"/>
        <circle cx="${x(r.zero_fa)}" cy="${cy}" r="${rad(r.intact)}" fill="${MC.d1}" stroke="var(--bg)" stroke-width="2"/>
        <circle cx="${x(r.ft_fa)}" cy="${cy}" r="${rad(r.intact)}" fill="${MC.d3_full}" stroke="var(--bg)" stroke-width="2"/>
        <text x="${x(r.zero_fa) + rad(r.intact) + 6}" y="${cy + 4}">${P(r.zero_fa, 0)}</text></g>`;
    });
    el.innerHTML = svg(W, H, g);
    el.querySelectorAll(".row").forEach((n) => {
      const r = rows[Number(n.dataset.i)];
      n.addEventListener("pointermove", (e) => tip(T.sceneTip(num(r.off_nadir, 1), dayShort(r.date), fmt(r.intact), P(r.zero_fa, 1), P(r.ft_fa, 1), (r.snow || 0) >= 0.1), e));
      n.addEventListener("pointerleave", untip);
    });
  });
}

function chartCapacity() {
  const C = RES.capacity, N = [0, 50, 100, 200, 500, 1000, 2000];
  const at = (s, n) => {                                     // linear between the saved steps
    if (n <= 0) return 0;
    const ks = N.filter((k) => k > 0), v = (k) => (s === "random" ? C.random[String(k)] : C[s][String(k)]);
    let lo = 0, vlo = 0;
    for (const k of ks) { if (n <= k) return vlo + ((v(k) - vlo) * (n - lo)) / (k - lo); lo = k; vlo = v(k); }
    return vlo;
  };
  const series = [["k200_full", MC.d3_full, 3], ["k200_frozen", MC.d3_frozen, 2], ["zero_shot", MC.d1, 2.5], ["random", "#74889b", 1.5]];
  let marker = 500;
  const el = $("c-cap");
  const draw = () => {
    const W = el.clientWidth, H = el.clientHeight;
    if (!W) return;
    const m = { l: 44, r: 16, t: 12, b: 36 }, ymax = 260;
    const x = (n) => m.l + (n / 2000) * (W - m.l - m.r), y = (v) => H - m.b - (Math.min(v, ymax) / ymax) * (H - m.t - m.b);
    let g = `<g class="grid">${[0, 50, 100, 150, 200, 250].map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end">${v}</text>`).join("")}</g>`;
    g += [0, 500, 1000, 1500, 2000].map((n) => `<text x="${x(n)}" y="${H - m.b + 18}" text-anchor="middle">${fmt(n)}</text>`).join("");
    g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 2}" text-anchor="middle">${T.capAxis}</text>`;
    g += `<polyline points="${m.l},${y(0)} ${x(250)},${y(250)}" fill="none" stroke="#74889b" stroke-dasharray="1 4" stroke-width="1.5"/><text x="${x(250) + 6}" y="${y(250) + 12}" style="font-size:11.5px">${T.perfect}</text>`;
    for (const [s, col, w] of series) {
      const pts = N.map((n) => `${x(n)},${y(s === "random" ? (n ? C.random[String(n)] : 0) : n ? C[s][String(n)] : 0)}`).join(" ");
      g += `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${w}" stroke-linejoin="round" ${s === "random" ? 'stroke-dasharray="4 3"' : ""}/>`;
    }
    const f = at("k200_full", marker), z = at("zero_shot", marker);
    g += `<line x1="${x(marker)}" x2="${x(marker)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--ink-3)" stroke-dasharray="2 3"/>
      <circle cx="${x(marker)}" cy="${y(f)}" r="5" fill="${MC.d3_full}" stroke="var(--bg)" stroke-width="2"/>
      <circle cx="${x(marker)}" cy="${y(z)}" r="4" fill="${MC.d1}" stroke="var(--bg)" stroke-width="2"/>
      <text class="lab" x="${x(marker) + (marker > 1500 ? -8 : 8)}" y="${y(f) - 8}" text-anchor="${marker > 1500 ? "end" : "start"}">${fmt(Math.round(f))}</text>
      <text x="${x(marker) + (marker > 1500 ? -8 : 8)}" y="${y(z) - 6}" text-anchor="${marker > 1500 ? "end" : "start"}">${fmt(Math.round(z))}</text>`;
    g += `<rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" class="hit"/>`;
    el.innerHTML = svg(W, H, g);
    $("cap-out").textContent = T.capSlider(fmt(marker));
    const hit = el.querySelector(".hit");
    hit.addEventListener("pointermove", (e) => {
      const r = el.getBoundingClientRect(), n = Math.max(50, Math.min(2000, Math.round((((e.clientX - r.left - m.l) / (W - m.l - m.r)) * 2000) / 50) * 50));
      tip(T.capTip(fmt(n), fmt(Math.round(at("k200_full", n))), fmt(Math.round(at("zero_shot", n))), fmt(Math.round(at("random", n)))), e);
    });
    hit.addEventListener("pointerleave", untip);
    hit.addEventListener("click", (e) => {
      const r = el.getBoundingClientRect();
      marker = Math.max(50, Math.min(2000, Math.round((((e.clientX - r.left - m.l) / (W - m.l - m.r)) * 2000) / 50) * 50));
      $("cap-n2").value = marker; draw();
    });
  };
  $("cap-n2").addEventListener("input", (e) => { marker = Number(e.target.value); draw(); });
  mount(el, draw);
}

function chartReview() {
  const V = RES.review, S = [0, 10, 20, 30, 40, 50];
  const series = [["zero_shot", MC.d1, 2.5], ["k200_full", MC.d3_full, 3], ["k200_frozen", MC.d3_frozen, 2]];
  const val = (s, p) => (V[s][`${p}%`] || {}).false_alarm_rate;
  mount($("c-review"), (el, W, H) => {
    const m = { l: 44, r: 16, t: 12, b: 36 }, ymax = 0.4;
    const x = (p) => m.l + (p / 50) * (W - m.l - m.r), y = (v) => H - m.b - (v / ymax) * (H - m.t - m.b);
    let g = `<g class="grid">${ticksPct(ymax, 4).map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end">${P(v, 0)}</text>`).join("")}</g>`;
    g += S.map((p) => `<text x="${x(p)}" y="${H - m.b + 18}" text-anchor="middle">${P(p / 100, 0)}</text>`).join("");
    g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 2}" text-anchor="middle">${T.reviewAxis}</text>`;
    for (const [s, col, w] of series) {
      g += `<polyline points="${S.map((p) => `${x(p)},${y(val(s, p))}`).join(" ")}" fill="none" stroke="${col}" stroke-width="${w}" stroke-linejoin="round"/>`;
      g += S.map((p) => `<circle cx="${x(p)}" cy="${y(val(s, p))}" r="3.5" fill="${col}" stroke="var(--bg)" stroke-width="1.5"/>`).join("");
    }
    g += `<text class="lab" x="${x(20) + 8}" y="${y(val("k200_full", 20)) - 10}">${P(val("k200_full", 20), 1)}</text>`;
    g += `<rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" class="hit"/>`;
    el.innerHTML = svg(W, H, g);
    const hit = el.querySelector(".hit");
    hit.addEventListener("pointermove", (e) => {
      const r = el.getBoundingClientRect(), p = Math.max(0, Math.min(50, Math.round((((e.clientX - r.left - m.l) / (W - m.l - m.r)) * 50) / 10) * 10));
      tip(T.reviewTip(p, P(val("zero_shot", p), 1), P(val("k200_full", p), 1), P(val("k200_frozen", p), 1)), e);
    });
    hit.addEventListener("pointerleave", untip);
  });
}

function chartAlign() {
  const C = RES.alignment.conditions, keys = ["none", "scene_median", "ours"].filter((k) => C[k]);
  const el = $("c-align"); el.style.height = `${keys.length * 46 + 40}px`;
  const lo = 0.28, hi = 0.46;
  mount(el, (el, W, H) => {
    const m = { l: W < 480 ? 130 : 190, r: 20, t: 6, b: 34 }, x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
    let g = `<g class="grid">${[0.30, 0.35, 0.40, 0.45].map((v) => `<line x1="${x(v)}" x2="${x(v)}" y1="${m.t}" y2="${H - m.b}"/><text x="${x(v)}" y="${H - m.b + 18}" text-anchor="middle">${P(v, 0)}</text>`).join("")}</g>`;
    keys.forEach((k, i) => {
      const c = C[k], cy = m.t + i * 46 + 23, col = k === "ours" ? MC.d3_full : MC.d1;
      g += `<text class="lab" x="${m.l - 14}" y="${cy + 4}" text-anchor="end">${T.alignNames[k]}</text>
        <line x1="${x(c.fa_ci[0])}" x2="${x(c.fa_ci[1])}" y1="${cy}" y2="${cy}" stroke="${col}" stroke-width="2"/>
        <line x1="${x(c.fa_ci[0])}" x2="${x(c.fa_ci[0])}" y1="${cy - 6}" y2="${cy + 6}" stroke="${col}" stroke-width="2"/><line x1="${x(c.fa_ci[1])}" x2="${x(c.fa_ci[1])}" y1="${cy - 6}" y2="${cy + 6}" stroke="${col}" stroke-width="2"/>
        <circle cx="${x(c.fa)}" cy="${cy}" r="6" fill="${col}" stroke="var(--bg)" stroke-width="2"/><text x="${x(c.fa_ci[1]) + 8}" y="${cy + 4}">${P(c.fa, 1)}</text>`;
    });
    el.innerHTML = svg(W, H, g);
  });
  const d = RES.alignment.diff;
  if (d) $("align-note").textContent = T.alignNote(num(d.fa * 100, 1), num(d.fa_ci[0] * 100, 1), num(d.fa_ci[1] * 100, 1));
}

function chartRules() {
  const m = Object.fromEntries(RES.models.map((x) => [x.key, x]));
  const rows = [["diff", RES.rules.diff.recall, "#5d6f82"], ["struct", RES.rules.struct.recall, "#5d6f82"], ["d1", m.d1 && m.d1.recall, MC.d1], ["d3", m.d3_full && m.d3_full.recall, MC.d3_full]].filter((r) => r[1] != null);
  $("c-rules").innerHTML = `<div class="hbars">${rows.map(([k, v, col]) => `<div class="hb"><span>${T.ruleNames[k]}</span><span class="ht"><span style="width:${v * 100}%;background:${col}"></span></span><b>${P(v, 0)}</b></div>`).join("")}</div>`;
}

function chartSize() {
  const S = RES.size, names = Object.keys(S), cols = [MC.d1, MC.d4, MC.d3_full];
  const bins = S[names[0]].map((r) => (LANG === "tr" ? r.bin.replace(/,/g, ".") : r.bin));
  $("size-legend").innerHTML = names.map((n, i) => `<span><i class="dot" style="background:${cols[i]}"></i>${T.sizeModels[n] || n}</span>`).join("");
  mount($("c-size"), (el, W, H) => {
    const m = { l: 44, r: 10, t: 14, b: 40 }, ymax = 0.5;
    const gw = (W - m.l - m.r) / bins.length, bw = Math.min(26, (gw - 24) / names.length);
    const y = (v) => H - m.b - (Math.min(v, ymax) / ymax) * (H - m.t - m.b);
    let g = `<g class="grid">${ticksPct(ymax, 5).map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end">${P(v, 0)}</text>`).join("")}</g>`;
    bins.forEach((b, i) => {
      const cx = m.l + gw * i + gw / 2;
      g += `<text x="${cx}" y="${H - m.b + 18}" text-anchor="middle">${b}</text>`;
      names.forEach((n, j) => {
        const r = S[n][i], v = r.false_alarm_rate || 0, x0 = cx - (names.length * (bw + 3)) / 2 + j * (bw + 3);
        g += `<rect class="bar" data-tip="${esc(`<b>${T.sizeModels[n] || n}</b>, ${b} m²<br>${P(v, 1)} · ${fmt(r.intact)} ${LANG === "tr" ? "sağlam bina" : "intact buildings"}`)}" x="${x0}" y="${y(v)}" width="${bw}" height="${y(0) - y(v)}" rx="3" fill="${cols[j]}"/>`;
      });
    });
    g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 2}" text-anchor="middle">${T.areaAxis}</text>`;
    el.innerHTML = svg(W, H, g);
    el.querySelectorAll(".bar").forEach((b) => { b.addEventListener("pointermove", (e) => tip(b.dataset.tip, e)); b.addEventListener("pointerleave", untip); });
  });
}

function statsGradcam() {
  const G = RES.gradcam, o = G["43.6° snow-free"], v = G["6.0° near-vertical"];
  const st = [];
  if (o) st.push([`R = ${num(o.mean_resultant_length, 2)}`, T.gcStat1(o.mean_resultant_length, sci(o.rayleigh_p), o.buildings)]);
  if (v) st.push([`R = ${num(v.mean_resultant_length, 2)}`, T.gcStat2(v.mean_resultant_length, num(v.rayleigh_p, 2), v.buildings)]);
  if (o && v) st.push([`${P(o.median_attention_inside_footprint, 0)} / ${P(v.median_attention_inside_footprint, 0)}`, T.gcStat3(P(o.median_attention_inside_footprint, 0), P(v.median_attention_inside_footprint, 0))]);
  $("s-gc").innerHTML = st.map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");
}

// ---------------------------------------------------------------- method
function renderMethod() {
  const a = TILE_BY_ID.get(ALIGN_TILE), region = SPLIT_REGION;
  const pics = [
    `<div class="pic"><img src="/api/image/${HERO_TILE}/pre.jpg" alt=""><img class="ov" src="/api/outline/${HERO_TILE}.png" alt="" style="opacity:1"><span class="lbl">${T.picPre}</span></div>`,
    `<div class="pic split2"><div><img src="/api/image/${ALIGN_TILE}/post.jpg" alt="" style="transform:translate(${a ? (-a.dx / 1024) * 100 : 0}%, ${a ? (-a.dy / 1024) * 100 : 0}%)"><img class="ov" src="/api/outline/${ALIGN_TILE}.png" alt="" style="opacity:1"><span class="lbl">${T.picRaw}${a ? ` · ${num(a.shift_px, 0)} px` : ""}</span></div>
      <div><img src="/api/image/${ALIGN_TILE}/post.jpg" alt=""><img class="ov" src="/api/outline/${ALIGN_TILE}.png" alt="" style="opacity:1"><span class="lbl">${T.picAligned}</span></div></div>`,
    `<div class="pic" style="background:var(--raised)">${unetSvg()}</div>`,
    `<div class="pic"><img src="/api/image/${HERO_TILE}/post.jpg" alt=""><img class="ov" id="met-ov" alt=""><span class="lbl">${T.picVerdict}</span></div>`,
    `<div class="pic" style="background:var(--raised)">${splitSvg(region)}<span class="lbl">${T.picSplit(T.regions[region])}</span></div>`,
  ];
  $("method-root").innerHTML = `<header class="page-head"><h1>${T.metTitle}</h1><p>${T.metLede}</p></header>
    <ol class="route" style="list-style:none;padding:0">${T.st.map(([h, p], i) => `<li class="station"><span class="no">${i + 1}</span><h3>${h}</h3>${pics[i]}<p>${p}</p></li>`).join("")}</ol>
    <section class="sec" style="margin-top:36px"><div class="grid2">
      <div><h2>${T.metModels}</h2><dl class="deflist">${T.defModels.map(([d, t]) => `<dt>${d}</dt><dd>${t}</dd>`).join("")}</dl></div>
      <div><h2>${T.metMetrics}</h2><dl class="deflist">${T.defMetrics.map(([d, t]) => `<dt>${d}</dt><dd>${t}</dd>`).join("")}</dl></div></div></section>
    <section class="sec"><div class="grid2">
      <div class="prose"><h2>${T.metReliability}</h2><p>${T.metReliabilityText}</p></div>
      <div class="prose"><h2>${T.metLimits}</h2><ul>${T.limits.map((l) => `<li>${l}</li>`).join("")}</ul></div></div></section>`;
  if (META.models.includes("d3_turkey_k200_full")) overlayWithFallback($("met-ov"), "d3_turkey_k200_full", HERO_TILE);
  else { $("met-ov").src = `/api/reference/${HERO_TILE}.png`; }
}

function unetSvg() {
  // two encoder towers with shared weights, fusion at each scale, one decoder, a 4-class map
  const W = 200, H = 200, lv = [0, 1, 2, 3];
  const enc = (x0, label) => lv.map((i) => `<rect x="${x0}" y="${30 + i * 30}" width="${34 - i * 5}" height="22" rx="3" fill="#2e74bf" opacity="${0.55 + i * 0.12}"/>`).join("")
    + `<text x="${x0 + 15}" y="20" text-anchor="middle" style="font-size:11px;fill:#a3b3c2">${label}</text>`;
  let g = enc(10, T.unetPre) + enc(58, T.unetPost);
  g += lv.map((i) => `<circle cx="${112}" cy="${41 + i * 30}" r="6" fill="#cdb27e"/><line x1="${92 - i * 5}" x2="${106}" y1="${41 + i * 30}" y2="${41 + i * 30}" stroke="#74889b"/>`).join("");
  g += lv.map((i) => `<rect x="${126 + i * 4}" y="${120 - i * 30}" width="${22 + i * 4}" height="22" rx="3" fill="#4aa3ff" opacity="${0.5 + (3 - i) * 0.15}"/><line x1="118" x2="${126 + i * 4}" y1="${41 + (3 - i) * 30}" y2="${131 - i * 30}" stroke="#74889b" stroke-dasharray="2 2"/>`).join("");
  g += `<rect x="134" y="154" width="54" height="30" rx="3" fill="url(#cls)"/><text x="161" y="196" text-anchor="middle" style="font-size:10.5px;fill:#a3b3c2">${T.unetOut}</text>`;
  g += `<text x="44" y="164" text-anchor="middle" style="font-size:10.5px;fill:#a3b3c2">${T.unetEnc}</text><text x="112" y="164" text-anchor="middle" style="font-size:10.5px;fill:#a3b3c2">${T.unetFuse}</text><text x="160" y="16" text-anchor="middle" style="font-size:10.5px;fill:#a3b3c2">${T.unetDec}</text>`;
  const defs = `<defs><linearGradient id="cls"><stop offset="0" stop-color="#0c141c"/><stop offset=".33" stop-color="#2fb59f"/><stop offset=".66" stop-color="#f2a93b"/><stop offset="1" stop-color="#ef5350"/></linearGradient></defs>`;
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${defs}${g}</svg>`;
}

function splitSvg(region) {
  const tiles = META.tiles.filter((t) => t.region === region);
  if (!tiles.length) return "";
  const s = Math.min(...tiles.map((t) => t.bounds[0][0])), n = Math.max(...tiles.map((t) => t.bounds[1][0]));
  const w = Math.min(...tiles.map((t) => t.bounds[0][1])), e = Math.max(...tiles.map((t) => t.bounds[1][1]));
  const k = Math.cos((((s + n) / 2) * Math.PI) / 180), span = Math.max((e - w) * k, n - s), pad = 10, size = 200 - 2 * pad;
  const X = (lo) => pad + (((lo - w) * k) / span) * size, Y = (la) => pad + ((n - la) / span) * size;
  const col = { test: "#4aa3ff", pool: "#5d6f82", unused: "#2a3a4a" };
  const r = tiles.map((t) => `<rect x="${X(t.bounds[0][1])}" y="${Y(t.bounds[1][0])}" width="${Math.max(1, X(t.bounds[1][1]) - X(t.bounds[0][1]) - 0.6)}" height="${Math.max(1, Y(t.bounds[0][0]) - Y(t.bounds[1][0]) - 0.6)}" fill="${col[t.split] || col.unused}"/>`).join("");
  return `<svg viewBox="0 0 200 200" preserveAspectRatio="xMidYMid meet">${r}</svg>`;
}

// ---------------------------------------------------------------- about
function renderAbout() {
  $("about-root").innerHTML = `<header class="page-head"><h1>${T.aboutTitle}</h1><p>${T.aboutLede}</p></header>
    <div class="about-grid">
      <div class="prose">
        <h2>${T.aboutProject}</h2><p>${T.aboutProjectText}</p>
        <h2 style="margin-top:28px">${T.aboutNot}</h2><ul>${T.notList.map((x) => `<li>${x}</li>`).join("")}</ul>
        <h2 style="margin-top:28px">${T.aboutData}</h2><ul>${T.dataList.map((x) => `<li>${x}</li>`).join("")}</ul>
      </div>
      <div>
        <div class="card"><h3 style="margin:0 0 6px">${T.aboutPeople}</h3><p><b>${T.author}</b></p><p class="sub">${T.advisor}</p><p class="sub">${T.school}</p></div>
        <div class="qr-card" style="margin-top:14px"><img src="/static/img/qr_github.svg" alt="GitHub QR"><p>${T.qrText}<br><span class="sub">github.com/Mehmetalpertugtekin/quake-damage-tr</span></p></div>
        <h3 style="margin:22px 0 4px">${T.links}</h3>
        <div class="links">
          <a href="https://github.com/Mehmetalpertugtekin/quake-damage-tr" target="_blank" rel="noopener">${T.linkGithub}<span>github.com</span></a>
          <a href="/docs" target="_blank">${T.linkApi}<span>${T.linkApiSub}</span></a>
          <a href="/api/health" target="_blank">${T.linkHealth}<span>/api/health</span></a>
        </div>
      </div>
    </div>`;
}
