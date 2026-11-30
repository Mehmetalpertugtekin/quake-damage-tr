"use strict";
const $ = (id) => document.getElementById(id);
let LANG = "tr";
try { LANG = localStorage.getItem("demo-lang") === "en" ? "en" : "tr"; } catch (e) { /* storage blocked: keep Turkish */ }
let T = I18N[LANG];
const fmt = (n) => n.toLocaleString(T.locale);
const num = (x, d) => x.toLocaleString(T.locale, { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x) => { const v = num(x * 100, x < 0.1 ? 1 : 0); return LANG === "tr" ? `%${v}` : `${v}%`; };
const day = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString(T.locale, { day: "numeric", month: "short", year: "numeric" });
const modelName = (m) => T.models[m] || m;
const BAND_STYLE = {
  clear:   { color: "#1f5fad", fillColor: "#1f5fad", fillOpacity: 0.40, weight: 1.2 },
  mixed:   { color: "#7d98bb", fillColor: "#7d98bb", fillOpacity: 0.30, weight: 1.2 },
  oblique: { color: "#97a8ba", fillColor: "#b6c3d1", fillOpacity: 0.28, weight: 1.2, dashArray: "3 3" },
};
// share of a tile's buildings called destroyed: one red hue, light to dark
const DMG_STEPS = [[0, "#f3ebe8"], [0.0001, "#ecc9bf"], [0.02, "#df9e8c"], [0.05, "#cc735c"], [0.10, "#b04c35"], [0.20, "#82291a"]];
const NOT_EVALUATED = { color: "#97a8ba", weight: 1, fillColor: "#ffffff", fillOpacity: 0.06, dashArray: "2 4" };
let mapLayer = "angle";

let META, map, current = null, filter = "all";
const rects = new Map();
const DOT_ZOOM = 13;               // below this zoom, nearby tiles are merged into one labelled marker
let groupLayer = null;
let postLayer = null, selectedRect = null;

init();

async function init() {
  META = await (await fetch("/api/meta")).json();
  applyStatic();
  buildMap();
  buildIntro();
  const sel = $("model");
  fillModels();
  $("lang").addEventListener("click", () => setLang(LANG === "tr" ? "en" : "tr"));
  sel.addEventListener("change", () => { restyleAll(); renderModelSummary(); if (current) { showPrediction(); $("cmp").hidden = true; } });
  document.querySelectorAll("input[name=maplayer]").forEach((r) => r.addEventListener("change", (e) => { mapLayer = e.target.value; restyleAll(); }));
  $("compare").addEventListener("click", compareAll);
  if (META.models.length < 2) $("compare").hidden = true;
  restyleAll(); renderModelSummary();
  $("run").addEventListener("click", runModel);
  document.querySelectorAll("input[name=layer]").forEach((r) => r.addEventListener("change", updateOverlay));
  $("opacity").addEventListener("input", updateOverlay);
  $("split").addEventListener("input", (e) => setSplit(e.target.value));
  document.querySelectorAll(".seg").forEach((b) => b.addEventListener("click", () => setFilter(b.dataset.filter)));
  $("find").addEventListener("change", (e) => {
    const t = META.tiles.find((x) => x.number === Number(e.target.value));
    if (t) select(t.id, true); else e.target.setCustomValidity(T.noTile);
  });
  $("find").addEventListener("input", (e) => e.target.setCustomValidity(""));
  setSplit(50);
}

function fillModels() {
  const sel = $("model"), keep = sel.value;
  if (!META.models.length) {
    sel.innerHTML = `<option>${T.noModel}</option>`; sel.disabled = true; $("run").disabled = true; return;
  }
  sel.innerHTML = META.models.map((m) => `<option value="${m}">${modelName(m)}</option>`).join("");
  if (keep && META.models.includes(keep)) sel.value = keep;
}

function applyStatic() {
  // every fixed text in index.html carries the key of its translation
  document.documentElement.lang = LANG;
  document.title = T.pageTitle;
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = T[el.dataset.i18n]; });
  document.querySelectorAll("[data-i18n-aria]").forEach((el) => el.setAttribute("aria-label", T[el.dataset.i18nAria]));
  document.querySelectorAll("[data-i18n-alt]").forEach((el) => el.setAttribute("alt", T[el.dataset.i18nAlt]));
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => el.setAttribute("placeholder", T[el.dataset.i18nPlaceholder]));
  document.querySelectorAll("[data-i18n-class]").forEach((el) => { el.textContent = T.classes[Number(el.dataset.i18nClass)]; });
  $("lang").textContent = T.langButton;
  $("lang").setAttribute("aria-label", T.langLabel); $("lang").title = T.langLabel;
  $("tag-after").textContent = current ? T.afterOn(day(current.date)) : T.after;
}

function setLang(l) {
  LANG = l; T = I18N[l];
  try { localStorage.setItem("demo-lang", l); } catch (e) { /* not saved: fine for this session */ }
  applyStatic(); fillModels(); buildIntro(); restyleAll(); renderModelSummary();
  if (current) { renderTileText(current); showPrediction(); $("cmp").hidden = true; }
}

function buildMap() {
  map = L.map("map", { zoomControl: true, preferCanvas: false });
  // basemap only when online; the demo works without it
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: "&copy; OpenStreetMap contributors", opacity: 0.55,
  }).addTo(map);
  const all = [];
  for (const t of META.tiles) {
    const r = L.rectangle(t.bounds, { ...BAND_STYLE[t.band] }).addTo(map);
    r.bindTooltip(() => tooltipFor(t), { sticky: true });
    r.on("click", () => select(t.id, false));
    rects.set(t.id, r); all.push(t.bounds);
  }
  groupLayer = L.layerGroup().addTo(map);
  // keep the bottom-left legend clear of the data
  map.fitBounds(L.latLngBounds(all.flat()), { paddingTopLeft: [270, 30], paddingBottomRight: [40, 40] });
  map.whenReady(() => { map.on("zoomend", updateDots); updateDots(); });
}

function updateDots() {
  // At city scale a 330 m tile is a speck, so nearby tiles are merged into one marker that
  // carries the number: share of buildings destroyed (damage layers) or mean image angle.
  if (!groupLayer) return;
  groupLayer.clearLayers();
  if (map.getZoom() >= DOT_ZOOM) return;
  const reach = 60, groups = [];       // px: tiles closer than this to a group's first tile join it
  for (const t of META.tiles) {
    if (filter !== "all" && t.split !== "test") continue;
    const c = [(t.bounds[0][0] + t.bounds[1][0]) / 2, (t.bounds[0][1] + t.bounds[1][1]) / 2];
    const p = map.project(c, map.getZoom());
    let g = groups.find((x) => Math.hypot(x.p.x - p.x, x.p.y - p.y) < reach);
    if (!g) { g = { p, tiles: [], lat: 0, lng: 0 }; groups.push(g); }
    g.tiles.push(t); g.lat += c[0]; g.lng += c[1];
  }
  for (const g of groups) {
    const n = g.tiles.length, at = [g.lat / n, g.lng / n];
    let fill, text, tip, ink = "#1c2833";
    if (mapLayer === "angle") {
      const ang = g.tiles.reduce((a, t) => a + t.off_nadir, 0) / n;
      const band = ang < 28 ? "clear" : ang <= 35 ? "mixed" : "oblique";
      fill = { clear: "#1f5fad", mixed: "#7d98bb", oblique: "#dfe5ec" }[band];
      if (band !== "oblique") ink = "#ffffff";
      text = `${num(ang, 0)}°`;
      tip = T.clusterAngle(n, num(ang, 1));
    } else {
      let b = 0, d = 0;
      for (const t of g.tiles) { const c = tileCounts(t); if (c) { b += c[0]; d += c[1]; } }
      if (!b) { fill = "#ffffff"; text = "–"; tip = T.clusterNoData(n); }
      else {
        const share = d / b;
        fill = DMG_STEPS.filter(([lo]) => share >= lo).pop()[1];
        if (share >= 0.05) ink = "#ffffff";
        text = pct(share);
        const who = mapLayer === "reference" ? T.refShort : modelName($("model").value);
        tip = T.clusterDamage(n, who, fmt(d), fmt(b));
      }
    }
    const size = Math.round(Math.min(64, 30 + 4 * Math.sqrt(n)));
    const icon = L.divIcon({ className: "", iconSize: [size, size],
      html: `<div class="cluster" style="width:${size}px;height:${size}px;background:${fill};color:${ink}">${text}</div>` });
    const m = L.marker(at, { icon, keyboard: false }).addTo(groupLayer);
    m.bindTooltip(tip, { direction: "top", offset: [0, -size / 2] });
    m.on("click", () => map.fitBounds(L.latLngBounds(g.tiles.flatMap((t) => t.bounds)), { padding: [30, 30], maxZoom: 15 }));
  }
}

function tileCounts(t) {
  // [buildings, destroyed] for the chosen layer, or null when this layer has no data for the tile.
  // Damage layers cover the test half only, so the reference and every model are compared on the same tiles.
  if (t.split !== "test") return null;
  if (mapLayer === "reference") return META.overview.reference[t.id] || null;
  const m = META.overview.models[$("model").value];
  const v = m && m[t.id];
  return v ? [v[0], v[2]] : null;
}

function styleFor(t) {
  if (mapLayer === "angle") return { ...BAND_STYLE[t.band] };
  const c = tileCounts(t);
  if (!c || !c[0]) return { ...NOT_EVALUATED };
  const share = c[1] / c[0];
  const fill = DMG_STEPS.filter(([lo]) => share >= lo).pop()[1];
  return { color: "#5d6b78", weight: 0.6, fillColor: fill, fillOpacity: 0.85 };
}

function tooltipFor(t) {
  const head = T.tileHead(t.number, num(t.off_nadir, 0), day(t.date));
  if (mapLayer === "angle") return head;
  const c = tileCounts(t);
  if (!c) return `${head}<br>${T.tileNoData}`;
  const who = mapLayer === "reference" ? T.refShort : modelName($("model").value);
  return `${head}<br>${T.tileDamage(who, fmt(c[1]), fmt(c[0]))}`;
}

function restyleAll() {
  for (const t of META.tiles) {
    const r = rects.get(t.id);
    if (r === selectedRect) continue;
    r.setStyle(styleFor(t));
  }
  if (map) updateDots();
  renderLegend();
}

function renderLegend() {
  if (mapLayer === "angle") {
    $("legend-body").innerHTML = `<p class="legend-title">${T.legendAngle}</p>
      <p><span class="sw sw-clear"></span>${T.legendClear}</p>
      <p><span class="sw sw-mixed"></span>28–35°</p>
      <p><span class="sw sw-oblique"></span>${T.legendOblique}</p>`;
    return;
  }
  const who = mapLayer === "reference" ? T.refLong : modelName($("model").value);
  $("legend-body").innerHTML = `<p class="legend-title">${T.legendShare}<br><span class="sub">${who}</span></p>`
    + DMG_STEPS.map(([, col], i) => `<p><span class="ramp" style="background:${col}"></span>${T.steps[i]}</p>`).join("")
    + `<p><span class="sw" style="border:1.5px dashed #97a8ba;background:transparent"></span>${T.legendNotTest}</p>`;
}

function renderModelSummary() {
  const s = META.overview.summary[$("model").value];
  if (!s) { $("model-summary").textContent = T.noSummary; return; }
  $("model-summary").textContent = T.summary({ tiles: fmt(s.tiles), buildings: fmt(s.buildings), pred: fmt(s.predicted_destroyed),
    found: fmt(s.destroyed_found), ref: fmt(s.reference_destroyed), wrong: fmt(s.predicted_destroyed - s.destroyed_found) });
}

async function compareAll() {
  const t = current;
  if (!t) return;
  $("compare").disabled = true; $("run").disabled = true;
  const out = [];
  try {
    for (const m of META.models) {
      $("status").textContent = T.running(modelName(m));
      const r = await fetch(`/api/predict/${m}/${t.id}`, { method: "POST" });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      out.push([m, await r.json()]);
    }
    if (current !== t) return;
    $("status").textContent = T.compared(out.length);
    $("cmp").innerHTML = out.map(([m, res]) => {
      const intact = res.reference[0], dest = res.reference[2];
      const line = (dest ? T.cmpFound(fmt(res.destroyed_found), fmt(dest)) : T.cmpNoDestroyed)
        + (intact ? T.cmpFa(fmt(res.false_alarms), fmt(intact), pct(res.false_alarms / intact)) : "");
      return `<figure><div class="mini"><img src="/api/image/${t.id}/post.jpg" alt=""><img class="ov" src="/api/overlay/${m}/${t.id}/buildings.png" alt="${T.verdictsOf(modelName(m))}"></div>
        <figcaption><strong>${modelName(m)}</strong><br>${line}</figcaption></figure>`;
    }).join("");
    $("cmp").hidden = false;
    $("cmp").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
    showPrediction();
  } catch (e) {
    $("status").textContent = T.cmpFailed(e.message);
  } finally { $("compare").disabled = false; $("run").disabled = false; }
}

function setFilter(f) {
  filter = f;
  document.querySelectorAll(".seg").forEach((b) => b.setAttribute("aria-pressed", b.dataset.filter === f));
  for (const t of META.tiles) {
    const r = rects.get(t.id), show = f === "all" || t.split === "test";
    if (show && !map.hasLayer(r)) r.addTo(map);
    if (!show && map.hasLayer(r)) map.removeLayer(r);
  }
  updateDots();
}

function buildIntro() {
  const scenes = new Set(META.tiles.map((t) => t.scene)).size;
  const test = META.tiles.filter((t) => t.split === "test").length;
  $("intro-stats").textContent = T.introStats(fmt(META.tiles.length), scenes, fmt(test));

  const destroyed = (t) => t.reference.destroyed;
  const pick = (cands, key) => cands.sort((a, b) => key(b) - key(a))[0];
  const testTiles = META.tiles.filter((t) => t.split === "test");
  const sug = [
    [pick(testTiles.filter((t) => t.band === "clear"), destroyed), T.sugClear],
    [pick(testTiles.filter((t) => t.band === "mixed"), destroyed), T.sugMixed],
    [pick(testTiles.filter((t) => t.band === "oblique" && (t.snow ?? 0) >= 0.1), (t) => t.reference.intact), T.sugOblique],
  ].filter(([t]) => t);
  $("suggestions").innerHTML = sug.map(([t, why]) =>
    `<button type="button" data-tile="${t.id}"><strong>${T.tileTitle(t.number)}</strong><span>${why}, ${num(t.off_nadir, 0)}°, ${day(t.date)}</span></button>`).join("");
  $("suggestions").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => select(b.dataset.tile, true)));

  $("bands").innerHTML = ["clear", "mixed", "oblique"].map((b) => {
    const i = META.bands[b];
    const range = i.scenes ? T.bandRange(pct(i.fa_min), pct(i.fa_max), i.scenes) : T.bandNone;
    return `<div class="band"><span class="sw sw-${b}"></span><div><strong>${T.bands[b]}</strong><br>
      <span class="sub">${T.bandLead}: ${range}.</span></div></div>`;
  }).join("");
}

function select(id, fly) {
  const t = META.tiles.find((x) => x.id === id);
  if (!t) return;
  if (current && current.id === id) { if (fly) map.flyToBounds(t.bounds, { maxZoom: 16, duration: 0.6 }); return; }
  current = t;
  const prev = selectedRect && META.tiles.find((x) => rects.get(x.id) === selectedRect);
  selectedRect = rects.get(id);
  if (prev) rects.get(prev.id).setStyle(styleFor(prev));
  $("cmp").hidden = true; $("cmp").innerHTML = "";
  selectedRect.setStyle({ color: "#1c2833", weight: 3, fillOpacity: 0 });
  if (postLayer) map.removeLayer(postLayer);
  postLayer = L.imageOverlay(`/api/image/${id}/post.jpg`, t.bounds, { opacity: 0.95 }).addTo(map);
  selectedRect.bringToFront();
  if (fly) map.flyToBounds(t.bounds, { maxZoom: 16, duration: 0.6 });

  $("intro").hidden = true; $("tile").hidden = false;
  $("img-pre").src = `/api/image/${id}/pre.jpg`;
  $("img-post").src = `/api/image/${id}/post.jpg`;
  renderTileText(t);
  showPrediction();
}

function renderTileText(t) {
  $("t-title").textContent = T.tileTitle(t.number);
  $("t-sub").textContent = T.tileSub(day(t.date), t.scene, num(t.off_nadir, 1), T.halves[t.split] || t.split);
  $("tag-after").textContent = T.afterOn(day(t.date));
  renderNotice(t);
  $("foot").textContent = T.foot(t.align === "own", num(t.shift_px, 1), META.runtime);
}

function renderNotice(t) {
  const b = META.bands[t.band], n = $("notice");
  n.className = `notice ${t.band}`;
  const snowy = (t.snow ?? 0) >= 0.1;
  let txt = `<strong>${T.bands[t.band]}.</strong> `;
  if (b.scenes) txt += T.noticeRange(pct(b.fa_min), pct(b.fa_max));
  if (t.band === "oblique") txt += T.noticeOblique;
  if (snowy) txt += T.noticeSnow(pct(t.snow));
  n.innerHTML = txt;
}

async function showPrediction() {
  const t = current, model = $("model").value;
  $("result").hidden = true; $("status").textContent = "";
  setLayerAvailability(false);
  if (!t || !META.models.length) { updateOverlay(); return; }
  const res = await (await fetch(`/api/prediction/${model}/${t.id}`)).json();
  if (res && current === t) renderResult(res, true);
  updateOverlay();
}

async function runModel() {
  const t = current, model = $("model").value;
  if (!t) return;
  $("run").disabled = true; $("status").textContent = T.runningOne;
  try {
    const r = await fetch(`/api/predict/${model}/${t.id}`, { method: "POST" });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const res = await r.json();
    if (current === t) {
      renderResult(res, false);
      $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
      const l = document.querySelector("input[name=layer][value=buildings]"); l.checked = true;
      updateOverlay();
    }
  } catch (e) {
    $("status").textContent = T.failed(e.message);
  } finally { $("run").disabled = false; }
}

function renderResult(res, cached) {
  setLayerAvailability(true);
  $("status").textContent = cached ? T.saved(res.ran_at, num(res.seconds, 1)) : T.done(num(res.seconds, 1));
  const cm = res.confusion;
  $("r-rows").innerHTML = T.classes.map((c, i) =>
    `<tr><td><span class="k k${i + 1}"></span>${c}</td><td>${fmt(res.reference[i])}</td><td>${fmt(res.predicted[i])}</td></tr>`).join("")
    + `<tr><td>${T.total}</td><td>${fmt(res.buildings)}</td><td>${fmt(res.buildings)}</td></tr>`;
  $("r-cm").innerHTML = T.classes.map((c, i) =>
    `<tr><td>${c}</td>${cm[i].map((v, j) => `<td class="${i === j ? "hit" : ""}">${fmt(v)}</td>`).join("")}</tr>`).join("");
  const intact = res.reference[0], dest = res.reference[2];
  const parts = [];
  if (dest) parts.push(T.found(fmt(res.destroyed_found), fmt(dest)));
  else parts.push(T.noDestroyedHere);
  if (intact) parts.push(T.wrongly(fmt(res.false_alarms), fmt(intact), pct(res.false_alarms / intact)));
  if (res.agreement !== null) parts.push(T.agreement(pct(res.agreement)));
  $("r-summary").textContent = parts.join(" ");
  $("result").hidden = false;
}

function setLayerAvailability(hasPrediction) {
  for (const v of ["buildings", "pixels"]) {
    const el = document.querySelector(`input[name=layer][value=${v}]`);
    el.disabled = !hasPrediction;
    if (!hasPrediction && el.checked) document.querySelector("input[name=layer][value=none]").checked = true;
  }
}

function updateOverlay() {
  const layer = document.querySelector("input[name=layer]:checked").value, img = $("img-overlay");
  img.style.opacity = $("opacity").value / 100;
  if (!current || layer === "none") { img.hidden = true; img.removeAttribute("src"); return; }
  img.src = layer === "reference" ? `/api/reference/${current.id}.png`
                                  : `/api/overlay/${$("model").value}/${current.id}/${layer}.png`;
  img.hidden = false;
}

function setSplit(v) {
  $("after").style.clipPath = `inset(0 0 0 ${v}%)`;
  $("divider").style.left = `${v}%`;
}
