"""Build a local page to review the hand-made UAH test labels by eye.

    python scripts/make_uah_review.py
    xdg-open outputs/review/uah_test_review.html

The page shows each Spanish test photo (raw, before inpainting) with its labels
(green) and the regions that will be painted out (grey, dashed). Click a box to
flag it, drag on the photo to mark a missing sign, then "Exportar" downloads
uah_test_review.json. Progress is kept in the browser between sessions.

It only references local files (data/raw/uah, data/signs/catalog), so it is not
published anywhere: the UAH photos come without a license.
"""

from __future__ import annotations

import json
import os
import re

from roadsignai import REPO_ROOT
from roadsignai.data.uah import category, load_labels
from roadsignai.taxonomy import load_taxonomy

OUT = REPO_ROOT / "outputs" / "review" / "uah_test_review.html"


def main() -> None:
    labels = load_labels()
    tax = load_taxonomy()
    test = set(labels["test_categories"])
    images = [
        {"name": name, "labels": entry["labels"], "erase": entry["erase"]}
        for name, entry in sorted(labels["images"].items())
        if category(name) in test
    ]
    rel = lambda p: os.path.relpath(p, OUT.parent).replace("\\", "/")  # noqa: E731
    classes = [
        {
            "key": c.key,
            "name": c.name_es,
            "icon": rel(REPO_ROOT / "data" / "signs" / "catalog" / f"{c.key}.svg"),
        }
        for c in tax.classes
    ]
    data = {
        "imageDir": rel(REPO_ROOT / "data" / "raw" / "uah" / "images"),
        "classes": classes,
        "images": images,
    }
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"{len(images)} images -> {OUT}")


TEMPLATE = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Revisión UAH test</title>
<style>
:root {
  --bg: #f6f6f4; --panel: #ffffff; --ink: #1d1d1b; --muted: #6b6b66; --line: #deded8;
  --ok: #1f8a4c; --bad: #c62f2f; --miss: #d97706; --erase: #8a8a85; --accent: #2d5bd7;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #151515; --panel: #1f1f1e; --ink: #ecece8; --muted: #9a9a94; --line: #34342f;
          --ok: #3fbf74; --bad: #ef5a5a; --miss: #f59e0b; --erase: #8f8f88; --accent: #6b8cff; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.4 system-ui, sans-serif; }
header { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; padding: 10px 16px;
         border-bottom: 1px solid var(--line); background: var(--panel); position: sticky; top: 0; z-index: 5; }
header h1 { font-size: 16px; margin: 0 8px 0 0; }
.stat { color: var(--muted); }
.stat b { color: var(--ink); }
button, select { font: inherit; color: inherit; background: var(--panel); border: 1px solid var(--line);
                 border-radius: 6px; padding: 5px 10px; cursor: pointer; }
button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
button.okbtn { background: var(--ok); color: #fff; border-color: var(--ok); }
.spacer { flex: 1; }
main { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 16px; padding: 16px; }
@media (max-width: 900px) { main { grid-template-columns: 1fr; } }
.stage { position: relative; background: #000; border-radius: 8px; overflow: hidden; user-select: none; }
.stage img { display: block; width: 100%; height: auto; }
.stage svg { position: absolute; inset: 0; width: 100%; height: 100%; cursor: crosshair; }
.box { fill: none; stroke-width: 3; vector-effect: non-scaling-stroke; cursor: pointer; }
.box.label { stroke: var(--ok); }
.box.label.flag { stroke: var(--bad); stroke-width: 4; }
.box.erase { stroke: var(--erase); stroke-dasharray: 6 4; }
.box.erase.flag { stroke: var(--bad); }
.box.miss { stroke: var(--miss); stroke-width: 3; }
.tag { font: 600 22px system-ui, sans-serif; paint-order: stroke; stroke: #000; stroke-width: 4px; pointer-events: none; }
.tag.label { fill: #b8f5cf; } .tag.flag { fill: #ffc4c4; } .tag.erase { fill: #ddd; } .tag.miss { fill: #ffd38a; }
.stage.fixing { outline: 3px solid var(--miss); }
.lens { position: absolute; right: 10px; bottom: 10px; width: 260px; height: 260px; border: 2px solid #fff;
        border-radius: 6px; background: #000; pointer-events: none; display: none; }
.nav { display: flex; gap: 8px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
.nav .name { font-weight: 600; margin-right: auto; }
aside { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px;
        align-self: start; position: sticky; top: 70px; }
aside h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin: 12px 0 6px; }
aside h2:first-child { margin-top: 0; }
.item { display: grid; grid-template-columns: 34px 1fr; gap: 8px; align-items: center; padding: 6px;
        border-radius: 6px; border: 1px solid transparent; }
.item:hover { border-color: var(--line); }
.item img { width: 34px; height: 34px; object-fit: contain; }
.item .k { font-weight: 600; }
.item .n { color: var(--muted); font-size: 12px; }
.item select { width: 100%; margin-top: 4px; padding: 3px 6px; }
.item.flag .k { color: var(--bad); }
.dot { width: 34px; height: 34px; border-radius: 6px; border: 2px dashed var(--erase); }
.dot.miss { border: 2px solid var(--miss); }
.dot img { width: 100%; height: 100%; object-fit: contain; display: block; }
.dot.has { border-style: solid; }
.dot.other { display: grid; place-items: center; font-size: 10px; font-weight: 700; text-align: center; overflow: hidden; }
input.code { width: 100%; margin-top: 4px; font: inherit; color: inherit; background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 3px 6px; }
textarea { width: 100%; min-height: 56px; font: inherit; color: inherit; background: var(--bg);
           border: 1px solid var(--line); border-radius: 6px; padding: 6px; }
.help { color: var(--muted); font-size: 12px; margin-top: 10px; }
kbd { border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; font-size: 11px; }
.strip { display: flex; flex-wrap: wrap; gap: 2px; margin-top: 10px; }
.strip span { width: 10px; height: 10px; border-radius: 2px; background: var(--line); cursor: pointer; }
.strip span.ok { background: var(--ok); } .strip span.bad { background: var(--bad); }
.strip span.cur { outline: 2px solid var(--accent); }
</style>
</head>
<body>
<header>
  <h1>Revisión del test UAH</h1>
  <span class="stat"><b id="nDone">0</b> / <span id="nTotal">0</span> revisadas · <b id="nBad">0</b> con problemas</span>
  <span class="spacer"></span>
  <label class="stat">Mostrar
    <select id="filter"><option value="all">todas</option><option value="todo">pendientes</option><option value="bad">con problemas</option></select>
  </label>
  <button id="importBtn">Importar</button>
  <button class="primary" id="exportBtn">Exportar JSON</button>
  <input type="file" id="importFile" accept=".json" hidden>
</header>
<main>
  <section>
    <div class="stage" id="stage">
      <img id="photo" alt="">
      <svg id="overlay"></svg>
      <canvas class="lens" id="lens" width="260" height="260"></canvas>
    </div>
    <div class="nav">
      <span class="name" id="imgName"></span>
      <button id="prevBtn">← Anterior</button>
      <button class="okbtn" id="okBtn">Todo bien → (Enter)</button>
      <button id="nextBtn">Siguiente →</button>
    </div>
    <div class="strip" id="strip"></div>
  </section>
  <aside>
    <h2>Etiquetas</h2>
    <div id="labels"></div>
    <h2>Zonas que se borran</h2>
    <div id="erases"></div>
    <h2>Señales que faltan</h2>
    <div id="misses"></div>
    <h2>Nota</h2>
    <textarea id="note" placeholder="Opcional"></textarea>
    <div class="help">
      Verde: etiqueta. Gris discontinuo: se borra (fuera de la taxonomía o ilegible).
      Haz clic en una caja para marcarla mal. Arrastra sobre la foto para marcar una señal que falta.
      Caja desajustada: elige «caja mal» y arrastra la caja buena (el marco se pone naranja mientras tanto).
      La lupa sigue al ratón. <kbd>←</kbd> <kbd>→</kbd> navegar · <kbd>Enter</kbd> todo bien.
      El progreso se guarda en este navegador; al terminar pulsa «Exportar JSON».
    </div>
  </aside>
</main>
<script>
const DATA = /*DATA*/null;
const KEY = "roadsignai-uah-test-review-v1";
const STATUS = { label: [["ok", "correcta"], ["class", "clase mal"], ["box", "caja mal"], ["nosign", "no es señal"], ["erase", "debería borrarse"]],
                 erase: [["ok", "bien borrada"], ["label", "es una señal: decir cuál"]] };
const byKey = Object.fromEntries(DATA.classes.map(c => [c.key, c]));
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
const $ = id => document.getElementById(id);
let idx = 0, drag = null, fixing = null;  // fixing: index of the label whose box is being redrawn

function rec(name) {
  if (!state[name]) state[name] = { reviewed: false, labels: {}, erase: {}, missing: [], note: "" };
  return state[name];
}
function isBad(r) {
  if (!r) return false;
  return r.missing.length > 0 || r.note.trim() !== "" ||
    Object.values(r.labels).some(v => v.status !== "ok") || Object.values(r.erase).some(v => v.status !== "ok");
}
function visible() {
  const f = $("filter").value;
  return DATA.images.map((im, i) => i).filter(i => {
    const r = state[DATA.images[i].name];
    if (f === "todo") return !(r && r.reviewed);
    if (f === "bad") return isBad(r);
    return true;
  });
}
function dot(extra, key) {
  const c = key && byKey[key];
  if (c) return `<div class="dot ${extra} has"><img src="${c.icon}" alt="${key}" title="${c.name}"></div>`;
  const other = key && key.startsWith("other:") ? key.slice(6) : "";
  return `<div class="dot ${extra}${other ? " has other" : ""}" title="Fuera de la taxonomía">${other.replace(/[<>&"]/g, "")}</div>`;
}
function classSelect(value, onchange) {
  // Taxonomy key, or "other:<code>" for a sign outside the taxonomy (it stays painted out).
  const wrap = document.createElement("div");
  const s = document.createElement("select");
  s.innerHTML = `<option value="?">¿clase?</option>` + DATA.classes.map(c => `<option value="${c.key}">${c.key} — ${c.name}</option>`).join("")
    + `<option value="other">Otra señal (fuera de la taxonomía)…</option>`;
  const isOther = (value || "").startsWith("other:") || value === "other";
  s.value = isOther ? "other" : (value || "?");
  wrap.appendChild(s);
  if (isOther) {
    const t = document.createElement("input");
    t.type = "text"; t.placeholder = "Código, p. ej. S-13, R-303"; t.value = (value || "").replace(/^other:?/, "");
    t.className = "code";
    t.onchange = () => onchange(`other:${t.value.trim().toUpperCase()}`);
    wrap.appendChild(t);
  }
  s.onchange = () => onchange(s.value === "other" ? "other:" : s.value);
  return wrap;
}
function svgEl(tag, attrs) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
function render() {
  const im = DATA.images[idx], r = rec(im.name);
  $("photo").src = `${DATA.imageDir}/${im.name}`;
  $("imgName").textContent = `${idx + 1}. ${im.name}`;
  $("note").value = r.note;
  const svg = $("overlay");
  svg.innerHTML = "";
  const draw = () => {
    const w = $("photo").naturalWidth || 2048, h = $("photo").naturalHeight || 1360;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  };
  $("photo").onload = draw; draw();
  const addBox = (b, cls, text, onclick) => {
    const [l, t, rr, bb] = b;
    const rect = svgEl("rect", { x: l, y: t, width: rr - l, height: bb - t, class: `box ${cls}` });
    if (onclick) rect.addEventListener("mousedown", ev => { ev.stopPropagation(); onclick(); });
    svg.appendChild(rect);
    const tag = svgEl("text", { x: l, y: Math.max(22, t - 6), class: `tag ${cls}` });
    tag.textContent = text; svg.appendChild(tag);
  };
  const toggle = (group, i, bad) => {
    const cur = r[group][i]?.status || "ok";
    r[group][i] = { ...(r[group][i] || {}), status: cur === "ok" ? bad : "ok" };
    r.reviewed = true; save(); render();
  };
  im.labels.forEach(([key, ...b], i) => {
    const st = r.labels[i]?.status || "ok";
    addBox(b, `label${st !== "ok" ? " flag" : ""}`, key, () => toggle("labels", i, "class"));
  });
  im.erase.forEach((b, i) => {
    const st = r.erase[i]?.status || "ok";
    addBox(b, `erase${st !== "ok" ? " flag" : ""}`, st !== "ok" ? "¡etiquetar!" : "", () => toggle("erase", i, "label"));
  });
  r.missing.forEach(m => addBox(m.box, "miss", `falta ${m.key || "?"}`, null));
  im.labels.forEach(([key], i) => { if (r.labels[i]?.box) addBox(r.labels[i].box, "miss", `nueva ${key}`, null); });
  $("stage").classList.toggle("fixing", fixing !== null);

  const L = $("labels"); L.innerHTML = "";
  im.labels.forEach(([key], i) => {
    const st = r.labels[i]?.status || "ok", c = byKey[key];
    const d = document.createElement("div"); d.className = `item${st !== "ok" ? " flag" : ""}`;
    d.innerHTML = `<img src="${c.icon}" alt=""><div><div class="k">${key}</div><div class="n">${c.name}</div></div>`;
    const sel = document.createElement("select");
    sel.innerHTML = STATUS.label.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    sel.value = st;
    sel.onchange = () => {
      r.labels[i] = { ...(r.labels[i] || {}), status: sel.value };
      if (sel.value !== "box") delete r.labels[i].box;
      fixing = sel.value === "box" ? i : null;
      r.reviewed = true; save(); render();
    };
    d.lastChild.appendChild(sel);
    if (st === "box") {
      const b = document.createElement("button"); b.style.marginTop = "4px";
      b.textContent = fixing === i ? "Arrastra la caja buena en la foto…" : (r.labels[i].box ? "Volver a dibujar" : "Dibujar caja buena");
      b.onclick = () => { fixing = i; render(); };
      d.lastChild.appendChild(b);
    }
    if (st === "class") d.lastChild.appendChild(classSelect(r.labels[i].key, v => { r.labels[i].key = v; save(); render(); }));
    const newKey = st === "class" && byKey[r.labels[i].key] ? r.labels[i].key : null;
    if (newKey) { d.firstChild.src = byKey[newKey].icon; d.firstChild.title = `${key} → ${newKey}`; }
    else if (st === "class" && (r.labels[i].key || "").startsWith("other:")) d.firstChild.outerHTML = dot("", r.labels[i].key);
    L.appendChild(d);
  });
  if (!im.labels.length) L.innerHTML = `<div class="n">Ninguna</div>`;

  const E = $("erases"); E.innerHTML = "";
  im.erase.forEach((b, i) => {
    const st = r.erase[i]?.status || "ok";
    const d = document.createElement("div"); d.className = `item${st !== "ok" ? " flag" : ""}`;
    d.innerHTML = `${dot("", st === "label" ? r.erase[i].key : null)}<div><div class="k">Zona ${i + 1}</div></div>`;
    const sel = document.createElement("select");
    sel.innerHTML = STATUS.erase.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    sel.value = st;
    sel.onchange = () => { r.erase[i] = { ...(r.erase[i] || {}), status: sel.value }; r.reviewed = true; save(); render(); };
    d.lastChild.appendChild(sel);
    if (st === "label") d.lastChild.appendChild(classSelect(r.erase[i].key, v => { r.erase[i].key = v; save(); render(); }));
    E.appendChild(d);
  });
  if (!im.erase.length) E.innerHTML = `<div class="n">Ninguna</div>`;

  const M = $("misses"); M.innerHTML = "";
  r.missing.forEach((m, i) => {
    const d = document.createElement("div"); d.className = "item";
    d.innerHTML = `${dot("miss", m.key)}<div></div>`;
    d.lastChild.appendChild(classSelect(m.key, v => { m.key = v; save(); render(); }));
    const del = document.createElement("button"); del.textContent = "Quitar"; del.style.marginTop = "4px";
    del.onclick = () => { r.missing.splice(i, 1); save(); render(); };
    d.lastChild.appendChild(del);
    M.appendChild(d);
  });
  if (!r.missing.length) M.innerHTML = `<div class="n">Arrastra sobre la foto para añadir</div>`;
  stats();
}
function stats() {
  const done = DATA.images.filter(im => state[im.name]?.reviewed).length;
  const bad = DATA.images.filter(im => isBad(state[im.name])).length;
  $("nDone").textContent = done; $("nTotal").textContent = DATA.images.length; $("nBad").textContent = bad;
  const strip = $("strip"); strip.innerHTML = "";
  DATA.images.forEach((im, i) => {
    const s = document.createElement("span"), r = state[im.name];
    s.className = (isBad(r) ? "bad" : r?.reviewed ? "ok" : "") + (i === idx ? " cur" : "");
    s.title = im.name; s.onclick = () => { idx = i; render(); };
    strip.appendChild(s);
  });
}
function move(step) {
  fixing = null;
  const v = visible(); if (!v.length) return;
  const pos = v.findIndex(i => i >= idx + (step > 0 ? 1 : 0));
  let next;
  if (step > 0) next = pos === -1 ? v[0] : v[pos];
  else { const before = v.filter(i => i < idx); next = before.length ? before[before.length - 1] : v[v.length - 1]; }
  idx = next; render(); window.scrollTo({ top: 0 });
}
function toImage(ev) {
  const svg = $("overlay"), pt = svg.createSVGPoint();
  pt.x = ev.clientX; pt.y = ev.clientY;
  const p = pt.matrixTransform(svg.getScreenCTM().inverse());
  return [Math.round(p.x), Math.round(p.y)];
}
$("overlay").addEventListener("mousedown", ev => {
  drag = { start: toImage(ev), rect: svgEl("rect", { class: "box miss" }) };
  $("overlay").appendChild(drag.rect);
});
window.addEventListener("mousemove", ev => {
  lens(ev);
  if (!drag) return;
  const [x0, y0] = drag.start, [x1, y1] = toImage(ev);
  Object.entries({ x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) })
    .forEach(([k, v]) => drag.rect.setAttribute(k, v));
});
window.addEventListener("mouseup", ev => {
  if (!drag) return;
  const [x0, y0] = drag.start, [x1, y1] = toImage(ev); drag = null;
  if (Math.abs(x1 - x0) < 6 || Math.abs(y1 - y0) < 6) { render(); return; }
  const r = rec(DATA.images[idx].name);
  const box = [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)];
  if (fixing !== null) { r.labels[fixing].box = box; fixing = null; r.reviewed = true; save(); render(); return; }
  r.missing.push({ box: [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)], key: "?" });
  r.reviewed = true; save(); render();
});
function lens(ev) {
  const img = $("photo"), c = $("lens"), rect = img.getBoundingClientRect();
  const inside = ev.clientX >= rect.left && ev.clientX <= rect.right && ev.clientY >= rect.top && ev.clientY <= rect.bottom;
  c.style.display = inside && img.naturalWidth ? "block" : "none";
  if (!inside || !img.naturalWidth) return;
  const sx = (ev.clientX - rect.left) / rect.width * img.naturalWidth, sy = (ev.clientY - rect.top) / rect.height * img.naturalHeight;
  const half = 65, ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 260, 260);
  ctx.drawImage(img, sx - half, sy - half, half * 2, half * 2, 0, 0, 260, 260);
  const left = ev.clientX - rect.left < rect.width / 2;
  c.style.left = left ? "auto" : "10px"; c.style.right = left ? "10px" : "auto";
}
$("note").addEventListener("input", ev => { const r = rec(DATA.images[idx].name); r.note = ev.target.value; r.reviewed = true; save(); stats(); });
$("prevBtn").onclick = () => move(-1);
$("nextBtn").onclick = () => move(1);
$("okBtn").onclick = () => { rec(DATA.images[idx].name).reviewed = true; save(); move(1); };
$("filter").onchange = () => { const v = visible(); if (v.length && !v.includes(idx)) idx = v[0]; render(); };
window.addEventListener("keydown", ev => {
  if (["TEXTAREA", "SELECT", "INPUT"].includes(document.activeElement.tagName)) return;
  if (ev.key === "ArrowRight") move(1);
  else if (ev.key === "ArrowLeft") move(-1);
  else if (ev.key === "Enter") $("okBtn").click();
});
$("exportBtn").onclick = () => {
  const out = { exported: new Date().toISOString(), images: {} };
  DATA.images.forEach(im => { if (state[im.name]) out.images[im.name] = state[im.name]; });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: "application/json" }));
  a.download = "uah_test_review.json"; a.click();
};
$("importBtn").onclick = () => $("importFile").click();
$("importFile").onchange = async ev => {
  const f = ev.target.files[0]; if (!f) return;
  try { const d = JSON.parse(await f.text()); Object.assign(state, d.images || {}); save(); render(); }
  catch (e) { alert("No se pudo leer el JSON"); }
};
const firstTodo = DATA.images.findIndex(im => !state[im.name]?.reviewed);
idx = firstTodo === -1 ? 0 : firstTodo;
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
