"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
const pct = (x) => (x * 100).toFixed(x < 0.1 ? 1 : 0) + "%";
const BAND_STYLE = {
  clear:   { color: "#1f5fad", fillColor: "#1f5fad", fillOpacity: 0.40, weight: 1.2 },
  mixed:   { color: "#7d98bb", fillColor: "#7d98bb", fillOpacity: 0.30, weight: 1.2 },
  oblique: { color: "#97a8ba", fillColor: "#b6c3d1", fillOpacity: 0.28, weight: 1.2, dashArray: "3 3" },
};
const BAND_TEXT = {
  clear: "Near-vertical image (below 28°)",
  mixed: "Moderately oblique image (28–35°)",
  oblique: "Oblique image (above 35°)",
};
const CLASSES = ["intact", "damaged", "destroyed"];

let META, map, current = null, filter = "all";
const rects = new Map();
let postLayer = null, selectedRect = null;

init();

async function init() {
  META = await (await fetch("/api/meta")).json();
  buildMap();
  buildIntro();
  const sel = $("model");
  if (!META.models.length) {
    sel.innerHTML = "<option>no model in models/</option>"; sel.disabled = true; $("run").disabled = true;
  } else {
    sel.innerHTML = META.models.map((m) => `<option value="${m}">${m}</option>`).join("");
  }
  sel.addEventListener("change", () => current && showPrediction());
  $("run").addEventListener("click", runModel);
  document.querySelectorAll("input[name=layer]").forEach((r) => r.addEventListener("change", updateOverlay));
  $("opacity").addEventListener("input", updateOverlay);
  $("split").addEventListener("input", (e) => setSplit(e.target.value));
  document.querySelectorAll(".seg").forEach((b) => b.addEventListener("click", () => setFilter(b.dataset.filter)));
  $("find").addEventListener("change", (e) => {
    const t = META.tiles.find((x) => x.number === Number(e.target.value));
    if (t) select(t.id, true); else e.target.setCustomValidity("No tile with this number");
  });
  $("find").addEventListener("input", (e) => e.target.setCustomValidity(""));
  setSplit(50);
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
    r.bindTooltip(`Tile ${t.number}, ${t.off_nadir.toFixed(0)}°, ${t.date}`, { sticky: true });
    r.on("click", () => select(t.id, false));
    rects.set(t.id, r); all.push(t.bounds);
  }
  map.fitBounds(L.latLngBounds(all.flat()), { padding: [20, 20] });
}

function setFilter(f) {
  filter = f;
  document.querySelectorAll(".seg").forEach((b) => b.setAttribute("aria-pressed", b.dataset.filter === f));
  for (const t of META.tiles) {
    const r = rects.get(t.id), show = f === "all" || t.split === "test";
    if (show && !map.hasLayer(r)) r.addTo(map);
    if (!show && map.hasLayer(r)) map.removeLayer(r);
  }
}

function buildIntro() {
  const scenes = new Set(META.tiles.map((t) => t.scene)).size;
  const test = META.tiles.filter((t) => t.split === "test").length;
  $("intro-stats").textContent =
    `${fmt(META.tiles.length)} tiles from ${scenes} Maxar scenes; ${fmt(test)} of them form the test half used in the report.`;

  const destroyed = (t) => t.reference.destroyed;
  const pick = (cands, key) => cands.sort((a, b) => key(b) - key(a))[0];
  const testTiles = META.tiles.filter((t) => t.split === "test");
  const sug = [
    [pick(testTiles.filter((t) => t.band === "clear"), destroyed), "Near-vertical image with many destroyed buildings"],
    [pick(testTiles.filter((t) => t.band === "mixed"), destroyed), "Moderately oblique image"],
    [pick(testTiles.filter((t) => t.band === "oblique" && (t.snow ?? 0) >= 0.1), (t) => t.reference.intact), "Oblique and snowy: where the model fails"],
  ].filter(([t]) => t);
  $("suggestions").innerHTML = sug.map(([t, why]) =>
    `<button type="button" data-tile="${t.id}"><strong>Tile ${t.number}</strong><span>${why}, ${t.off_nadir.toFixed(0)}°, ${t.date}</span></button>`).join("");
  $("suggestions").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => select(b.dataset.tile, true)));

  $("bands").innerHTML = ["clear", "mixed", "oblique"].map((b) => {
    const i = META.bands[b];
    const range = i.scenes ? `false alarms ${pct(i.fa_min)}–${pct(i.fa_max)} of intact buildings in the ${i.scenes} scenes we analysed`
                           : "no analysed scenes";
    return `<div class="band"><span class="sw sw-${b}"></span><div><strong>${BAND_TEXT[b]}</strong><br>
      <span class="sub">xBD model without local training: ${range}.</span></div></div>`;
  }).join("");
}

function select(id, fly) {
  const t = META.tiles.find((x) => x.id === id);
  if (!t) return;
  current = t;
  if (selectedRect) selectedRect.setStyle({ ...BAND_STYLE[selectedRect._band] });
  selectedRect = rects.get(id); selectedRect._band = t.band;
  selectedRect.setStyle({ color: "#1c2833", weight: 3, fillOpacity: 0 });
  if (postLayer) map.removeLayer(postLayer);
  postLayer = L.imageOverlay(`/api/image/${id}/post.jpg`, t.bounds, { opacity: 0.95 }).addTo(map);
  selectedRect.bringToFront();
  if (fly) map.flyToBounds(t.bounds, { maxZoom: 16, duration: 0.6 });

  $("intro").hidden = true; $("tile").hidden = false;
  $("t-title").textContent = `Tile ${t.number}`;
  $("t-sub").textContent = `After image ${t.date}, Maxar scene ${t.scene}, ${t.off_nadir.toFixed(1)}° off-nadir, ${t.split} half`;
  $("tag-after").textContent = `After, ${t.date}`;
  $("img-pre").src = `/api/image/${id}/pre.jpg`;
  $("img-post").src = `/api/image/${id}/post.jpg`;
  renderNotice(t);
  const ref = t.reference;
  $("foot").textContent = `Reference: BRIGHT labels (from Copernicus EMS / UNOSAT maps). Post image aligned by our pipeline `
    + `(${t.align === "own" ? "own estimate" : "estimate from neighbouring tiles"}, shift ${t.shift_px} px). `
    + `Runtime: ${META.runtime}.`;
  showPrediction();
}

function renderNotice(t) {
  const b = META.bands[t.band], n = $("notice");
  n.className = `notice ${t.band}`;
  const snowy = (t.snow ?? 0) >= 0.1;
  let txt = `<strong>${BAND_TEXT[t.band]}.</strong> `;
  if (b.scenes) txt += `In our analysis, scenes in this range had ${pct(b.fa_min)}–${pct(b.fa_max)} of intact buildings wrongly called destroyed by the xBD model. `;
  if (t.band === "oblique") txt += "Treat a destroyed verdict here as unconfirmed and check it by eye. ";
  if (snowy) txt += `Fresh snow covers about ${pct(t.snow)} of the tile, which also raises false alarms.`;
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
  $("run").disabled = true; $("status").textContent = "Running on the CPU…";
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
    $("status").textContent = `The model did not run: ${e.message}`;
  } finally { $("run").disabled = false; }
}

function renderResult(res, cached) {
  setLayerAvailability(true);
  $("status").textContent = cached ? `Saved result from ${res.ran_at} (${res.seconds} s on the CPU)` : `Done in ${res.seconds} s on the CPU`;
  const cm = res.confusion;
  $("r-rows").innerHTML = CLASSES.map((c, i) =>
    `<tr><td><span class="k k${i + 1}"></span>${c}</td><td>${fmt(res.reference[i])}</td><td>${fmt(res.predicted[i])}</td></tr>`).join("")
    + `<tr><td>total</td><td>${fmt(res.buildings)}</td><td>${fmt(res.buildings)}</td></tr>`;
  $("r-cm").innerHTML = CLASSES.map((c, i) =>
    `<tr><td>${c}</td>${cm[i].map((v, j) => `<td class="${i === j ? "hit" : ""}">${fmt(v)}</td>`).join("")}</tr>`).join("");
  const intact = res.reference[0], dest = res.reference[2];
  const parts = [];
  if (dest) parts.push(`Found ${fmt(res.destroyed_found)} of ${fmt(dest)} destroyed buildings.`);
  else parts.push("The reference has no destroyed buildings here.");
  if (intact) parts.push(`Wrongly called ${fmt(res.false_alarms)} of ${fmt(intact)} intact buildings destroyed (${pct(res.false_alarms / intact)}).`);
  if (res.agreement !== null) parts.push(`Same class as the reference for ${pct(res.agreement)} of buildings.`);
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
