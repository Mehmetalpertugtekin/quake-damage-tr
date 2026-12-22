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
// dark theme: the colours here match the tokens in style.css
const BAND_HEX = { clear: "#4aa3ff", mixed: "#8ea4c0", oblique: "#5f7083" };
const BAND_STYLE = {
  clear:   { color: BAND_HEX.clear, fillColor: BAND_HEX.clear, fillOpacity: 0.32, weight: 1.2 },
  mixed:   { color: BAND_HEX.mixed, fillColor: BAND_HEX.mixed, fillOpacity: 0.24, weight: 1.2 },
  oblique: { color: BAND_HEX.oblique, fillColor: BAND_HEX.oblique, fillOpacity: 0.16, weight: 1.2, dashArray: "3 3" },
};
// share of a tile's buildings called destroyed: one red hue, dark (little) to bright (a lot) on the dark map
const DMG_STEPS = [[0, "#25313d"], [0.0001, "#4d2f2e"], [0.02, "#7d3729"], [0.05, "#b4462d"], [0.10, "#e4673b"], [0.20, "#ffa476"]];
const NOT_EVALUATED = { color: "#4b5c6d", weight: 1, fillColor: "#0c141c", fillOpacity: 0.1, dashArray: "2 4" };
let mapLayer = "angle";

let META, map, current = null, filter = "all";
const rects = new Map();
const DOT_ZOOM = 13;               // below this zoom, nearby tiles are merged into one labelled marker
let groupLayer = null;
let postLayer = null, selectedRect = null;
let pinLayer = null, baseLayer = null, basemapKind = "post";
const baseImgs = new Map();
const BASE_ZOOM = 12;              // satellite thumbnails from this zoom on
let alignOn = true, blinkTimer = null, lastPick = null;
const CLASS_HEX = ["#2fb59f", "#f2a93b", "#ef5350"];
const CAP_HEX = "#c39bff";
// the seven areas of the BRIGHT Türkiye tiles: every tile is within 8 km of one of these centres
const REGIONS = [["kahramanmaras", 37.585, 36.937], ["adiyaman", 37.764, 38.276], ["malatya", 38.355, 38.333],
  ["hatay", 36.202, 36.160], ["gaziantep", 37.066, 37.383], ["islahiye", 37.026, 36.631], ["osmaniye", 37.074, 36.247]];
let mapFitted = false;
const reliable = (t) => t.band !== "oblique" && (t.snow ?? 0) < 0.1;
const TILE_BY_ID = new Map();
let ALL_BOUNDS = null;
const CAP_STEPS = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000];
let capLayer = null, capCounts = null;
let tourIdx = -1, tourToken = 0;

const READY = init();

async function init() {
  META = await (await fetch("/api/meta")).json();
  for (const t of META.tiles) TILE_BY_ID.set(t.id, t);
  assignRegions();
  applyStatic();
  buildMap();
  buildIntro();
  const sel = $("model");
  fillModels();
  $("lang").addEventListener("click", () => setLang(LANG === "tr" ? "en" : "tr"));
  sel.addEventListener("change", onModelChange);
  document.querySelectorAll("input[name=maplayer]").forEach((r) => r.addEventListener("change", (e) => { mapLayer = e.target.value; restyleAll(); }));
  $("compare").addEventListener("click", compareAll);
  if (META.models.length < 2) $("compare").hidden = true;
  restyleAll(); renderModelSummary(); renderPriority(); renderCapacity();
  $("cap").addEventListener("input", renderCapacity);
  $("cap-map").addEventListener("change", renderCapacity);
  setupTour();
  $("run").addEventListener("click", runModel);
  $("back").addEventListener("click", deselect);
  document.querySelectorAll("[data-align]").forEach((b) => b.addEventListener("click", () => { stopBlink(); setAlign(b.dataset.align === "on"); }));
  $("blink").addEventListener("click", toggleBlink);
  $("outlines").addEventListener("change", updateOutline);
  document.querySelectorAll("input[name=basemap]").forEach((r) => r.addEventListener("change", (e) => {
    basemapKind = e.target.value;
    for (const o of baseImgs.values()) baseLayer.removeLayer(o);
    baseImgs.clear(); updateBasemap(); restyleAll();
  }));
  setupPicking(); setupHover(); setupTabs();
  document.querySelectorAll("input[name=layer]").forEach((r) => r.addEventListener("change", updateOverlay));
  $("opacity").addEventListener("input", updateOverlay);
  $("split").addEventListener("input", (e) => setSplit(e.target.value));
  document.querySelectorAll(".seg[data-filter]").forEach((b) => b.addEventListener("click", () => setFilter(b.dataset.filter)));
  $("find").addEventListener("change", (e) => {
    const t = META.tiles.find((x) => x.number === Number(e.target.value));
    if (t) select(t.id, true); else e.target.setCustomValidity(T.noTile);
  });
  $("find").addEventListener("input", (e) => e.target.setCustomValidity(""));
  setSplit(50);
}

function onModelChange() {
  restyleAll(); renderModelSummary(); renderPriority(); renderCapacity();
  if (current) { showPrediction(); $("cmp").hidden = true; }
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
  $("blink").textContent = blinkTimer ? T.blinkStop : T.blink;
  $("tag-after").textContent = current ? T.afterOn(day(current.date)) : T.after;
}

function setLang(l) {
  LANG = l; T = I18N[l];
  try { localStorage.setItem("demo-lang", l); } catch (e) { /* not saved: fine for this session */ }
  applyStatic(); fillModels(); buildIntro(); restyleAll(); renderModelSummary(); renderPriority(); renderCapacity();
  if (tourIdx >= 0) renderTourCard();
  if (window.onLangChange) window.onLangChange();
  if (current) { renderTileText(current); showPrediction(); $("cmp").hidden = true; if (lastPick) pickBuilding(...lastPick); }
}

function buildMap() {
  map = L.map("map", { zoomControl: true, preferCanvas: false, zoomSnap: 0.5 });
  map.createPane("basemap"); map.getPane("basemap").style.zIndex = 350;    // over the online map, under the tiles
  map.createPane("land"); map.getPane("land").style.zIndex = 150;           // offline outlines, under everything
  loadLand();
  baseLayer = L.layerGroup().addTo(map);
  // basemap only when online; the demo works without it
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: "&copy; OpenStreetMap contributors", opacity: 0.5, className: "osm",
  }).addTo(map);
  const all = [];
  for (const t of META.tiles) {
    const r = L.rectangle(t.bounds, { ...BAND_STYLE[t.band] }).addTo(map);
    r.bindTooltip(() => tooltipFor(t), { sticky: true });
    r.on("click", () => select(t.id, false));
    rects.set(t.id, r); all.push(t.bounds);
  }
  groupLayer = L.layerGroup().addTo(map);
  pinLayer = L.layerGroup().addTo(map);
  // keep the bottom-left legend clear of the data
  ALL_BOUNDS = L.latLngBounds(all.flat());
  fitAll(false);
  map.whenReady(() => {
    map.on("zoomend", restyleAll); map.on("moveend", updateBasemap);
    restyleAll(); updateBasemap();
  });
}

// Country and province outlines bundled with the demo (Natural Earth, public domain), so the overview map
// shows where the tiles are even without internet; the online map, when there is one, draws over them.
let landLabels = null;
async function loadLand() {
  let fc;
  try { fc = await (await fetch("/static/vendor/basemap/region.geojson")).json(); } catch (e) { return; }
  const style = (f) => f.properties.kind === "country"
    ? { pane: "land", stroke: f.properties.name_en !== "Turkey", color: "#2a3e52", weight: 1.2, dashArray: "4 4",
        fillColor: f.properties.name_en === "Turkey" ? "#132232" : "#0f1a25", fillOpacity: 1 }
    : { pane: "land", color: "#284057", weight: 1, fill: false };
  L.geoJSON(fc, { style, interactive: false, attribution: "Natural Earth" }).addTo(map);
  landLabels = L.layerGroup();
  for (const f of fc.features) {
    const p = f.properties, name = p.kind === "country" ? (LANG === "tr" ? p.name_tr : p.name_en) : p.name;
    if (p.kind === "country" && p.name_en === "Turkey") continue;
    L.marker([p.label[1], p.label[0]], { pane: "land", interactive: false, keyboard: false,
      icon: L.divIcon({ className: "", iconSize: [0, 0], html: `<div class="plabel ${p.kind}">${name}</div>` }) }).addTo(landLabels);
  }
  const toggle = () => { const z = map.getZoom(); if (z >= 7 && z <= 11) landLabels.addTo(map); else landLabels.remove(); };
  map.on("zoomend", toggle); toggle();
}

function fitAll(animate) {
  // the map may be built while its page is hidden (size 0); fit only once it has a size
  if (!map) return;
  if (!map.getSize().x) { if (!map._loaded) map.setView(ALL_BOUNDS.getCenter(), 8); return; }   // fitted once shown
  // clear of the toolbar and the legend, and of the presentation card while the tour runs
  const touring = document.body.classList.contains("touring");
  const opt = { paddingTopLeft: [310, 80], paddingBottomRight: [40, touring ? 320 : 40] };
  if (animate) map.flyToBounds(ALL_BOUNDS, { ...opt, duration: 0.8 }); else map.fitBounds(ALL_BOUNDS, opt);
  mapFitted = true;
}

function ensureMapView() {
  // called by the router whenever the map page becomes visible
  if (!map) return;
  map.invalidateSize(false);
  if (!mapFitted) fitAll(false);
  restyleAll(); updateBasemap();
}

function assignRegions() {
  for (const t of META.tiles) {
    const la = (t.bounds[0][0] + t.bounds[1][0]) / 2, lo = (t.bounds[0][1] + t.bounds[1][1]) / 2;
    let best = null, d = Infinity;
    for (const [key, rla, rlo] of REGIONS) {
      const e = Math.hypot(rla - la, (rlo - lo) * 0.8);
      if (e < d) { d = e; best = key; }
    }
    t.region = best;
  }
}

function regionTiles(key) { return META.tiles.filter((t) => t.region === key); }

function goRegion(key) {
  const tiles = regionTiles(key);
  if (!tiles.length) return;
  deselect();
  map.flyToBounds(L.latLngBounds(tiles.flatMap((t) => t.bounds)), { padding: [40, 40], maxZoom: 14, duration: 0.8 });
}

function regionChips(el, onPick) {
  el.innerHTML = REGIONS.map(([key]) => {
    const tiles = regionTiles(key), dest = tiles.reduce((a, t) => a + (t.split === "test" ? t.reference.destroyed : 0), 0);
    return `<button type="button" class="chip-btn" data-region="${key}"><strong>${T.regions[key]}</strong><span>${T.regionMeta(fmt(tiles.length))}</span></button>`;
  }).join("");
  el.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => onPick(b.dataset.region)));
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
  // area names under the markers, so the overview reads as a map even without the online basemap
  for (const [key] of REGIONS) {
    const tiles = META.tiles.filter((t) => t.region === key && (filter === "all" || t.split === "test"));
    if (!tiles.length) continue;
    const s = Math.min(...tiles.map((t) => t.bounds[0][0])), la = tiles.reduce((a, t) => a + t.bounds[0][1] + t.bounds[1][1], 0) / (2 * tiles.length);
    const p = map.project([s, la], map.getZoom()).add([0, 40]);
    L.marker(map.unproject(p, map.getZoom()), { interactive: false, keyboard: false,
      icon: L.divIcon({ className: "", iconSize: [0, 0], html: `<div class="rlabel">${T.regions[key]}<span>${T.regionMeta(fmt(tiles.length))}</span></div>` }) }).addTo(groupLayer);
  }
  for (const g of groups) {
    const n = g.tiles.length, at = [g.lat / n, g.lng / n];
    let fill, text, tip, ink = "#e7eef4";
    if (mapLayer === "angle") {
      const ang = g.tiles.reduce((a, t) => a + t.off_nadir, 0) / n;
      const band = ang < 28 ? "clear" : ang <= 35 ? "mixed" : "oblique";
      fill = BAND_HEX[band];
      ink = band === "oblique" ? "#e7eef4" : "#08131d";
      text = `${num(ang, 0)}°`;
      tip = T.clusterAngle(n, num(ang, 1));
    } else {
      let b = 0, d = 0;
      for (const t of g.tiles) { const c = tileCounts(t); if (c) { b += c[0]; d += c[1]; } }
      if (!b) { fill = "#1a2633"; text = "–"; tip = T.clusterNoData(n); }
      else {
        const share = d / b;
        fill = DMG_STEPS.filter(([lo]) => share >= lo).pop()[1];
        ink = share >= 0.10 ? "#1a0b06" : "#f3e9e6";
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
  // over the satellite basemap the fills thin out so the imagery shows through
  const overImagery = basemapKind !== "off" && map && map.getZoom() >= DOT_ZOOM;
  if (mapLayer === "angle") {
    const st = { ...BAND_STYLE[t.band] };
    if (overImagery) st.fillOpacity = 0.06;
    return st;
  }
  const c = tileCounts(t);
  if (!c || !c[0]) return { ...NOT_EVALUATED, fillOpacity: overImagery ? 0 : NOT_EVALUATED.fillOpacity };
  const share = c[1] / c[0];
  const fill = DMG_STEPS.filter(([lo]) => share >= lo).pop()[1];
  return { color: overImagery ? fill : "#3d5063", weight: overImagery ? 2.5 : 0.6, fillColor: fill, fillOpacity: overImagery ? 0.3 : 0.9 };
}

function updateBasemap() {
  // offline satellite basemap: a small copy of each tile's image, loaded for the tiles in view
  if (!map || basemapKind === "off" || map.getZoom() < BASE_ZOOM) {
    if (basemapKind === "off") { for (const o of baseImgs.values()) baseLayer.removeLayer(o); baseImgs.clear(); }
    return;
  }
  const view = map.getBounds().pad(0.4);
  for (const t of META.tiles) {
    if (baseImgs.has(t.id) || !view.intersects(t.bounds)) continue;
    const o = L.imageOverlay(`/api/thumb/${t.id}/${basemapKind}.jpg`, t.bounds, { pane: "basemap", interactive: false });
    o.on("error", () => { baseLayer.removeLayer(o); });
    baseLayer.addLayer(o); baseImgs.set(t.id, o);
  }
}

function priorityRanking() {
  const m = META.overview.models[$("model").value];
  if (!m) return null;
  const rows = META.tiles.filter((t) => t.split === "test" && m[t.id]).map((t) => ({ t, v: m[t.id] }));
  const byPred = (a, b) => b.v[2] - a.v[2] || a.t.number - b.t.number;
  const rel = rows.filter((r) => reliable(r.t)).sort(byPred), unrel = rows.filter((r) => !reliable(r.t)).sort(byPred);
  return { rel, unrel };
}

function renderPriority() {
  const r = priorityRanking();
  pinLayer.clearLayers();
  if (!r) { $("prio-lead").textContent = T.prioNone; $("prio-list").innerHTML = ""; $("prio-eval").textContent = ""; $("prio-unrel").hidden = true; return; }
  const K = 10, top = r.rel.slice(0, K);
  const row = ({ t, v }, i, cls) => `<li><button type="button" class="${cls}" data-tile="${t.id}"><span class="rank">${i + 1}</span>
    <span><strong>${T.tileTitle(t.number)}</strong> · ${T.prioPred(fmt(v[2]))}<span class="meta">${num(t.off_nadir, 0)}°, ${day(t.date)}</span></span>
    <span class="refn">${T.prioRef(fmt(v[1]))}</span></button></li>`;
  $("prio-lead").textContent = T.prioLead(modelName($("model").value));
  $("prio-list").innerHTML = top.map((x, i) => row(x, i, "")).join("");
  const found = top.reduce((a, x) => a + x.v[1], 0);
  const best = [...r.rel].sort((a, b) => b.v[1] - a.v[1]).slice(0, K).reduce((a, x) => a + x.v[1], 0);
  const total = r.rel.reduce((a, x) => a + x.v[1], 0);
  $("prio-eval").textContent = T.prioEval(K, fmt(found), fmt(best), fmt(total));
  $("prio-unrel").hidden = !r.unrel.length;
  $("prio-unrel-sum").textContent = T.prioUnrel(fmt(r.unrel.length), fmt(r.unrel.reduce((a, x) => a + x.v[2], 0)));
  $("prio-unrel-list").innerHTML = r.unrel.slice(0, 5).map((x, i) => row(x, i, "unrel")).join("");
  document.querySelectorAll(".prio-list button").forEach((b) => b.addEventListener("click", () => select(b.dataset.tile, true)));
  top.forEach(({ t }, i) => {
    const c = [(t.bounds[0][0] + t.bounds[1][0]) / 2, (t.bounds[0][1] + t.bounds[1][1]) / 2];
    const icon = L.divIcon({ className: "", iconSize: [26, 26], html: `<div class="pin">${i + 1}</div>` });
    L.marker(c, { icon, zIndexOffset: 1000, keyboard: false, title: T.tileTitle(t.number) }).on("click", () => select(t.id, true)).addTo(pinLayer);
  });
  updatePins();
}

function updatePins() {
  if (!pinLayer) return;
  const show = map.getZoom() >= BASE_ZOOM;
  if (show && !map.hasLayer(pinLayer)) pinLayer.addTo(map);
  if (!show && map.hasLayer(pinLayer)) map.removeLayer(pinLayer);
}

function tooltipFor(t) {
  const head = T.tileHead(t.number, num(t.off_nadir, 0), day(t.date));
  if (mapLayer === "angle") return capCounts && capCounts.get(t.id) ? `${head}<br>${T.capTileTip(fmt(capCounts.get(t.id)))}` : head;
  const c = tileCounts(t);
  if (!c) return `${head}<br>${T.tileNoData}`;
  const who = mapLayer === "reference" ? T.refShort : modelName($("model").value);
  const cap = capCounts && capCounts.get(t.id) ? `<br>${T.capTileTip(fmt(capCounts.get(t.id)))}` : "";
  return `${head}<br>${T.tileDamage(who, fmt(c[1]), fmt(c[0]))}${cap}`;
}

function restyleAll() {
  for (const t of META.tiles) {
    const r = rects.get(t.id);
    if (r === selectedRect) continue;
    r.setStyle(styleFor(t));
  }
  if (map) { updateDots(); updatePins(); }
  renderLegend();
}

function renderLegend() {
  if (mapLayer === "angle") {
    $("legend-body").innerHTML = `<p class="legend-sub">${T.legendAngle}</p>
      <div class="lg-swatches">
        <span><i class="sw sw-clear"></i>${T.legendClearShort}</span>
        <span><i class="sw sw-mixed"></i>28–35°</span>
        <span><i class="sw sw-oblique"></i>${T.legendObliqueShort}</span>
      </div>`;
    return;
  }
  const who = mapLayer === "reference" ? T.refLong : modelName($("model").value);
  $("legend-body").innerHTML = `<p class="legend-sub">${T.legendShare}: <b>${who}</b></p>
    <div class="ramp-bar">${DMG_STEPS.map(([, col]) => `<i style="background:${col}"></i>`).join("")}</div>
    <div class="ramp-ticks">${T.stepsShort.map((x) => `<span>${x}</span>`).join("")}</div>
    <p class="legend-sub"><i class="sw sw-none"></i>${T.legendNotTest}</p>`;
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
    if (lastPick) pickBuilding(...lastPick);
    $("cmp").innerHTML = `<h3>${T.cmpTitle}</h3><div class="cmp-grid">` + out.map(([m, res]) => {
      const intact = res.reference[0], dest = res.reference[2];
      const line = (dest ? T.cmpFound(fmt(res.destroyed_found), fmt(dest)) : T.cmpNoDestroyed)
        + (intact ? T.cmpFa(fmt(res.false_alarms), fmt(intact), pct(res.false_alarms / intact)) : "");
      return `<figure><div class="mini"><img src="/api/image/${t.id}/post.jpg" alt=""><img class="ov" src="/api/overlay/${m}/${t.id}/buildings.png" alt="${T.verdictsOf(modelName(m))}"></div>
        <figcaption><strong>${modelName(m)}</strong><br>${line}</figcaption></figure>`;
    }).join("") + "</div>";
    $("cmp").hidden = false;
    setTab("model");
    showPrediction();
  } catch (e) {
    $("status").textContent = T.cmpFailed(e.message);
  } finally { $("compare").disabled = false; $("run").disabled = false; }
}

function setFilter(f) {
  filter = f;
  document.querySelectorAll(".seg[data-filter]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.filter === f));
  for (const t of META.tiles) {
    const r = rects.get(t.id), show = f === "all" || t.split === "test";
    if (show && !map.hasLayer(r)) r.addTo(map);
    if (!show && map.hasLayer(r)) map.removeLayer(r);
  }
  updateDots();
}

function buildIntro() {
  regionChips($("regions"), goRegion);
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
  selectedRect.setStyle({ color: "#ffffff", weight: 3, fillOpacity: 0, dashArray: null });
  if (postLayer) map.removeLayer(postLayer);
  postLayer = L.imageOverlay(`/api/image/${id}/post.jpg`, t.bounds, { opacity: 0.95 }).addTo(map);
  selectedRect.bringToFront();
  if (fly) map.flyToBounds(t.bounds, { maxZoom: 16, duration: 0.6 });

  $("intro").hidden = true; $("tile").hidden = false;
  $("panel").scrollTop = 0; setTab("img"); $("tab-model-dot").hidden = true;
  stopBlink(); setAlign(true); $("outlines").checked = false; updateOutline(); clearPick();
  $("img-pre").src = `/api/image/${id}/pre.jpg`;
  $("img-post").src = `/api/image/${id}/post.jpg`;
  renderTileText(t);
  showPrediction();
}

function deselect() {
  stopBlink(); clearPick(); hideHover();
  if (selectedRect && current) selectedRect.setStyle(styleFor(current));
  if (postLayer) { map.removeLayer(postLayer); postLayer = null; }
  current = null; selectedRect = null;
  $("tile").hidden = true; $("intro").hidden = false; $("panel").scrollTop = 0;
}

function setAlign(on) {
  alignOn = on;
  document.querySelectorAll("[data-align]").forEach((b) => b.setAttribute("aria-pressed", String((b.dataset.align === "on") === on)));
  const t = current;
  // the package holds the aligned image; moving it back by (dx, dy) shows where it was before alignment
  $("img-post").style.transform = on || !t ? "" : `translate(${(-t.dx / 1024) * 100}%, ${(-t.dy / 1024) * 100}%)`;
  if (!on && !$("outlines").checked) { $("outlines").checked = true; updateOutline(); }
}

function toggleBlink() {
  if (blinkTimer) { stopBlink(); setAlign(true); return; }
  blinkTimer = setInterval(() => setAlign(!alignOn), 700);
  if (!$("outlines").checked) { $("outlines").checked = true; updateOutline(); }
  $("blink").textContent = T.blinkStop;
}

function stopBlink() {
  if (blinkTimer) clearInterval(blinkTimer);
  blinkTimer = null; $("blink").textContent = T.blink;
}

function updateOutline() {
  const img = $("img-outline");
  if (current && $("outlines").checked) { img.src = `/api/outline/${current.id}.png`; img.hidden = false; }
  else { img.hidden = true; img.removeAttribute("src"); }
}

function renderAlignInfo(t) {
  const m = num(t.shift_px * t.pixel_m, 1);
  let txt = T.alignInfo(num(t.shift_px, 1), m, T.alignSrc[t.align] || t.align);
  const a = t.ablation;
  if (a && a.none && a.ours && a.ours[0]) txt += T.alignAbl(fmt(a.none[1]), fmt(a.ours[1]), fmt(a.ours[0]));
  $("align-info").textContent = txt;
}

function setupPicking() {
  // a drag on the viewer moves the divider; a click picks the building under the pointer
  const split = $("split");
  let down = null;
  split.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now(), v: split.value }; });
  split.addEventListener("pointerup", (e) => {
    if (!down) return;
    const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y), quick = performance.now() - down.t < 450;
    if (moved < 5 && quick) {
      split.value = down.v; setSplit(down.v);
      const r = $("viewer").getBoundingClientRect();
      pickBuilding((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
    }
    down = null;
  });
}

function clearPick() { lastPick = null; $("bsel").hidden = true; $("bcard").hidden = true; }

// hovering the viewer outlines the building under the pointer and names its verdicts
let hoverTimer = null, hoverAt = null, hoverDown = false, hoverSeq = 0;
function setupHover() {
  const split = $("split");
  split.addEventListener("pointerdown", () => { hoverDown = true; hideHover(); });
  window.addEventListener("pointerup", () => { hoverDown = false; });
  split.addEventListener("pointerleave", hideHover);
  split.addEventListener("pointermove", (e) => {
    if (hoverDown || !current || e.pointerType === "touch") return;
    const r = $("viewer").getBoundingClientRect();
    hoverAt = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, e.clientX - r.left, e.clientY - r.top];
    if (!hoverTimer) hoverTimer = setTimeout(hoverLookup, 90);
  });
}

async function hoverLookup() {
  hoverTimer = null;
  const t = current, at = hoverAt, seq = ++hoverSeq;
  if (!t || !at) return;
  const b = await (await fetch(`/api/building/${t.id}?x=${at[0].toFixed(4)}&y=${at[1].toFixed(4)}`)).json();
  if (seq !== hoverSeq || current !== t || hoverDown) return;
  const box = $("bhover"), tip = $("htip");
  if (!b) { box.hidden = true; tip.hidden = true; return; }
  const [y0, x0, y1, x1] = b.box;
  Object.assign(box.style, { top: `${y0 * 100}%`, left: `${x0 * 100}%`, height: `${(y1 - y0) * 100}%`, width: `${(x1 - x0) * 100}%` });
  box.hidden = false;
  const m = $("model").value, p = b.models[m];
  const chip = (c) => `<b class="c${c}">${T.classes[c]}</b>`;
  tip.innerHTML = `${T.hoverHead(fmt(b.building), fmt(b.area_m2))}<br>${T.bRef}: ${chip(b.reference)}`
    + (p ? `<br>${modelName(m)}: ${chip(p[3])} ${pct(p[p[3]])}` : `<br><span class="sub">${T.hoverNotRun}</span>`);
  const vw = $("viewer").clientWidth, vh = $("viewer").clientHeight;
  tip.hidden = false;
  const th = tip.offsetHeight, tw = tip.offsetWidth;
  tip.style.left = `${Math.max(4, Math.min(at[2] + 14, vw - tw - 6))}px`;
  tip.style.top = `${at[3] + 14 + th > vh - 4 ? Math.max(4, at[3] - th - 12) : at[3] + 14}px`;
}

function hideHover() { hoverSeq++; $("bhover").hidden = true; $("htip").hidden = true; }

async function pickBuilding(fx, fy) {
  const t = current;
  if (!t) return;
  lastPick = [fx, fy];
  const b = await (await fetch(`/api/building/${t.id}?x=${fx.toFixed(4)}&y=${fy.toFixed(4)}`)).json();
  if (current !== t) return;
  const card = $("bcard");
  card.hidden = false;
  if (!b) { $("bsel").hidden = true; card.innerHTML = `<p class="sub">${T.bNone}</p>`; return; }
  const [y0, x0, y1, x1] = b.box, sel = $("bsel");
  Object.assign(sel.style, { top: `${y0 * 100}%`, left: `${x0 * 100}%`, height: `${(y1 - y0) * 100}%`, width: `${(x1 - x0) * 100}%` });
  sel.hidden = false;
  const chip = (c) => `<span class="chip c${c}">${T.classes[c]}</span>`;
  let html = `<h4>${T.bTitle(fmt(b.building), fmt(b.of), fmt(b.area_m2))}</h4>
    <div class="bm-head"><span>${T.bRef}</span>${chip(b.reference)}</div>`;
  const names = META.models.filter((m) => b.models[m]);
  if (!names.length) html += `<p class="sub" style="margin-top:8px">${T.bNotRun}</p>`;
  for (const m of names) {
    const p = b.models[m];
    html += `<div class="bm"><div class="bm-head"><strong>${modelName(m)}</strong>${chip(p[3])}</div>`
      + T.classes.map((c, i) => `<div class="pbar"><span>${c}</span><span class="track"><span class="fill" style="display:block;width:${(p[i] * 100).toFixed(1)}%;background:${CLASS_HEX[i]}"></span></span><span class="v">${pct(p[i])}</span></div>`).join("")
      + `</div>`;
  }
  card.innerHTML = html;
}

function renderTileText(t) {
  $("t-title").textContent = T.tileTitle(t.number);
  $("t-sub").textContent = T.tileSub(day(t.date), t.scene, num(t.off_nadir, 1), T.halves[t.split] || t.split);
  $("tag-after").textContent = T.afterOn(day(t.date));
  renderNotice(t);
  renderAlignInfo(t);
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
  $("result").hidden = true; $("model-empty").hidden = false; $("tab-model-dot").hidden = true; $("status").textContent = "";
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
      const l = document.querySelector("input[name=layer][value=buildings]"); l.checked = true;
      updateOverlay();
      if (lastPick) pickBuilding(...lastPick);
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
  $("result").hidden = false; $("model-empty").hidden = true; $("tab-model-dot").hidden = false;
}

function setupTabs() {
  $("tab-img").addEventListener("click", () => setTab("img"));
  $("tab-model").addEventListener("click", () => setTab("model"));
  $("tab-img").parentElement.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const next = $("tab-img").getAttribute("aria-selected") === "true" ? "model" : "img";
    setTab(next); $(`tab-${next}`).focus(); e.preventDefault();
  });
}

function setTab(name) {
  for (const n of ["img", "model"]) {
    const on = n === name;
    $(`tab-${n}`).setAttribute("aria-selected", String(on));
    $(`tab-${n}`).tabIndex = on ? 0 : -1;
    $(`pane-${n}`).hidden = !on;
  }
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

// ---------------------------------------------------------------- team capacity
function capacityFor(model, n) {
  // destroyed buildings found when a team checks the model's n most likely destroyed buildings
  const rank = META.capacity && META.capacity.models[model];
  if (!rank) return null;
  const top = rank.slice(0, n), counts = new Map();
  let found = 0, unrel = 0;
  for (const [id, d] of top) {
    found += d; counts.set(id, (counts.get(id) || 0) + 1);
    const t = TILE_BY_ID.get(id); if (t && !reliable(t)) unrel += 1;
  }
  return { found, unrel, counts };
}

function renderCapacity() {
  const box = $("cap-box");
  if (!META.capacity) { box.hidden = true; drawCapLayer(null, 0); return; }
  const n = CAP_STEPS[Number($("cap").value)], total = META.capacity.destroyed_total;
  const perfect = Math.min(n, total), random = (n * total) / META.capacity.buildings;
  $("cap-n").textContent = T.capN(fmt(n));
  const c = capacityFor($("model").value, n);
  $("cap-map").disabled = !c;
  if (!c) { $("cap-bars").innerHTML = ""; $("cap-text").textContent = T.capNone; drawCapLayer(null, n); return; }
  const bar = (label, v, cls) => `<div class="cbar"><span class="lab">${label}</span><span class="track"><span class="fill ${cls}" style="width:${(100 * v / perfect).toFixed(1)}%"></span></span><span class="v">${fmt(Math.round(v))}</span></div>`;
  $("cap-bars").innerHTML = bar(modelName($("model").value), c.found, "m") + bar(T.capRandom, random, "r") + bar(T.capPerfect, perfect, "p");
  $("cap-text").textContent = T.capText(fmt(n), fmt(c.found), fmt(Math.round(random)), fmt(total), fmt(c.counts.size), fmt(c.unrel));
  drawCapLayer($("cap-map").checked ? c.counts : null, n);
}

function drawCapLayer(counts, n) {
  if (capLayer) { map.removeLayer(capLayer); capLayer = null; }
  capCounts = counts;
  $("cap-legend").hidden = !counts;
  if (!counts) return;
  $("cap-legend-text").textContent = T.capLegend(fmt(n));
  capLayer = L.layerGroup();
  for (const [id, k] of counts) {
    const t = TILE_BY_ID.get(id);
    if (t) L.rectangle(t.bounds, { color: CAP_HEX, weight: k >= 10 ? 3.5 : 2, fill: false, interactive: false }).addTo(capLayer);
  }
  capLayer.addTo(map);
}

// ---------------------------------------------------------------- presentation mode
const TOUR_TILES = { align: "turkey-earthquake_00000602", snow: "turkey-earthquake_00000619", correct: "turkey-earthquake_00000918" };
const TOUR_PICKS = { snow: [0.9726, 0.6866], correct: [0.7210, 0.7906] };     // building centres (results/error_gallery/cases.csv)
const MODEL_ZERO = "d1_xbd_zero_shot", MODEL_FT = "d3_turkey_k200_full";
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const gentle = () => (matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth");

function setupTour() {
  $("tour-start").addEventListener("click", () => (tourIdx >= 0 ? exitTour() : goTour(0)));
  $("tour-prev").addEventListener("click", () => goTour(tourIdx - 1));
  $("tour-next").addEventListener("click", () => (tourIdx === T.tour.length - 1 ? exitTour() : goTour(tourIdx + 1)));
  $("tour-exit").addEventListener("click", exitTour);
  // arrows, PageUp/PageDown (presentation clickers) and Esc, while the tour is open
  document.addEventListener("keydown", (e) => {
    if (tourIdx < 0 || e.altKey || e.ctrlKey || e.metaKey) return;
    if (["ArrowRight", "PageDown"].includes(e.key)) { e.preventDefault(); $("tour-next").click(); }
    else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); if (tourIdx > 0) goTour(tourIdx - 1); }
    else if (e.key === "Escape") { e.preventDefault(); exitTour(); }
  }, true);
}

function tourContext() {
  const n = 500, t = TILE_BY_ID.get(TOUR_TILES.align);
  const z = capacityFor(MODEL_ZERO, n), f = capacityFor(MODEL_FT, n);
  const total = META.capacity ? META.capacity.destroyed_total : 0, all = META.capacity ? META.capacity.buildings : 1;
  return { tiles: fmt(META.tiles.length), scenes: new Set(META.tiles.map((x) => x.scene)).size, n: fmt(n), zero: z ? fmt(z.found) : "–", full: f ? fmt(f.found) : "–", random: fmt(Math.round((n * total) / all)),
           px: t ? num(t.shift_px, 0) : "–", m: t ? num(t.shift_px * t.pixel_m, 0) : "–" };
}

function renderTourCard() {
  const [title, text] = T.tour[tourIdx], n = T.tour.length;
  $("tour-step").textContent = T.tourStep(tourIdx + 1, n);
  $("tour-dots").innerHTML = T.tour.map((_, i) => `<i class="${i === tourIdx ? "on" : i < tourIdx ? "done" : ""}"></i>`).join("");
  $("tour-title").textContent = typeof title === "function" ? title(tourContext()) : title;
  $("tour-text").textContent = text(tourContext());
  $("tour-prev").disabled = tourIdx === 0;
  $("tour-next").textContent = tourIdx === n - 1 ? T.tourEnd : T.tourNext;
  $("tour-start").setAttribute("aria-pressed", "true");
}

function exitTour() {
  tourIdx = -1; tourToken += 1;
  $("tour").hidden = true; $("tour-start").setAttribute("aria-pressed", "false");
  document.body.classList.remove("touring");
}

async function goTour(i) {
  if (i < 0 || i >= T.tour.length) return;
  if (window.showRoute) window.showRoute("map");
  tourIdx = i; const token = ++tourToken;
  $("tour").hidden = false; document.body.classList.add("touring");
  renderTourCard();
  try { await TOUR_STEPS[i](() => token === tourToken); } catch (e) { console.warn("tour step", i, e); }
}

function setModel(name) {
  if (!META.models.includes(name) || $("model").value === name) return;
  $("model").value = name; onModelChange();
}

function setMapLayer(v) {
  const r = document.querySelector(`input[name=maplayer][value=${v}]`);
  if (r) r.checked = true;
  mapLayer = v; restyleAll();
}

function setCapMap(on, n) {
  if (n) $("cap").value = String(CAP_STEPS.indexOf(n));
  $("cap-map").checked = on; renderCapacity();
}

function overview(f, layer, model) {
  stopBlink(); deselect(); setFilter(f); if (model) setModel(model); setMapLayer(layer); setCapMap(false);
  fitAll(true);
}

async function ensurePredictions(tile, models) {
  for (const m of models) if (META.models.includes(m)) await fetch(`/api/predict/${m}/${tile}`, { method: "POST" });
}

const TOUR_STEPS = [
  async () => overview("all", "angle", MODEL_ZERO),
  async () => overview("test", "model", MODEL_ZERO),
  async () => overview("test", "model", MODEL_FT),
  async () => {
    stopBlink(); deselect(); setFilter("test"); setModel(MODEL_FT); setMapLayer("model"); setCapMap(true, 500);
    // zoom to the tile with the most buildings on the checklist, so the purple frames are visible
    const top = capCounts && [...capCounts.entries()].sort((a, b) => b[1] - a[1])[0];
    const t = top && TILE_BY_ID.get(top[0]);
    if (t) map.flyTo([(t.bounds[0][0] + t.bounds[1][0]) / 2, (t.bounds[0][1] + t.bounds[1][1]) / 2], 14, { duration: 0.8 });
    $("cap-box").scrollIntoView({ behavior: gentle(), block: "center" });
  },
  async (live) => {
    setCapMap(false); setFilter("all"); setModel(MODEL_ZERO);
    select(TOUR_TILES.align, true); setTab("img");
    $("viewer").scrollIntoView({ behavior: gentle(), block: "start" });
    await wait(900); if (!live()) return;
    stopBlink(); setAlign(false);
    await wait(1600); if (!live() || blinkTimer) return;
    toggleBlink();
  },
  async (live) => {
    stopBlink(); setCapMap(false); setFilter("all");
    select(TOUR_TILES.snow, true);
    $("status").textContent = T.runningOne;
    await ensurePredictions(TOUR_TILES.snow, [MODEL_ZERO, MODEL_FT]); if (!live()) return;
    await showPrediction(); if (!live()) return;
    const l = document.querySelector("input[name=layer][value=buildings]"); if (!l.disabled) { l.checked = true; updateOverlay(); }
    setTab("img");
    await pickBuilding(...TOUR_PICKS.snow);
    $("bcard").scrollIntoView({ behavior: gentle(), block: "center" });
  },
  async (live) => {
    stopBlink(); setCapMap(false); setFilter("all"); setModel(MODEL_FT);
    select(TOUR_TILES.correct, true);
    await compareAll(); if (!live()) return;
    await pickBuilding(...TOUR_PICKS.correct);
    setTab("model");
    $("cmp").scrollIntoView({ behavior: gentle(), block: "start" });
  },
  async () => overview("test", "model", MODEL_FT),
];
