{
const $ = i => document.getElementById(i), esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";"), show = s => s === " " ? "␣" : s.replace(/\n/g, "↵").replace(/^ /, "␣"), pct = x => x > .995 ? "100%" : x < .005 ? "0%" : Math.round(x * 100) + "%", isD = s => /^\d$/.test(s), css = v => getComputedStyle(document.body).getPropertyValue(v);
const PRE = ["6 + 7", "26 + 47", "30 + 69", "2615 + 4738", "2661 + 4738", "63 - 27", "2615 - 4738"], ROLE = [[16, 11, "this column"], [16, 0, "this column"], [16, 7, "this column"], [16, 8, "this column"], [16, 10, "next column"], [16, 6, "next column"]];
let meta, emb, T, slot = 0, layer = 23, ready = false, wait = {}, n = 0, busy = false, turn = 0, timer = 0, turned = null, slopeFor = "";
const S = { a: 26, op: "+", b: 47, space: true, flip: false };

/* ---------- the model, in a worker */
let W; try { W = new Worker("engine.js"); } catch (e) { fail(e.message); }
function fail(m) { $("loadt").innerHTML = '<span class="err">The model copy could not load (' + esc(m) + "). The example still works.</span>"; }
if (W) {
  W.onerror = e => fail(e.message || "worker");
  W.onmessage = ({ data: d }) => {
    if (d.progress != null) { $("bar").firstChild.style.width = 100 * Math.min(1, d.progress) + "%"; $("loadt").textContent = `Loading the model copy: ${Math.round(d.progress * meta0.bytes / 1e6)} of ${Math.round(meta0.bytes / 1e6)} MB. You can explore 26 + 47 meanwhile.`; return; }
    if (d.ready) { ready = true; $("load").hidden = true; $("go").disabled = false; $("try").disabled = false; if (S.a + S.op + S.b !== T.a + T.op + T.b || !S.space || S.flip) go(); else draw(); return; }
    if (d.id == null) return fail(d.error); const w = wait[d.id]; delete wait[d.id]; if (w) d.error ? w[1](Error(d.error)) : w[0](d.trace);
  };
}
const ask = q => new Promise((r, j) => { wait[++n] = [r, j]; W.postMessage({ id: n, ...q }); });

/* ---------- sums */
function parse(s) {
  const m = s.replace(/[−–]/g, "-").replace(/\s/g, "").match(/^(\d+)([+\-*x×/÷])(\d+)=?$/i);
  if (!m) return "Type two whole numbers with + or − between them, like 26 + 47."; if (!"+-".includes(m[2])) return "Only + and −. Nobody has traced × and ÷ in this model yet, so there would be no steps to show.";
  const a = +m[1], b = +m[3]; if (a > 99999 || b > 99999) return "Up to five digits per number, please. This copy was fitted on that range."; return { a, op: m[2], b };
}
const truth = t => t.op === "+" ? +t.a + +t.b : t.a - t.b, dig = (x, p) => p < 0 || p >= String(x).length ? null : +String(x)[String(x).length - 1 - p];
async function go() {
  if (!ready) return; busy = true; $("hero").setAttribute("aria-busy", true); $("go").disabled = true; stop();
  try { T = await ask(S); turned = null; turn = 0; slopeFor = ""; $("slope").innerHTML = ""; $("tryt").textContent = ""; slot = pick(); draw(); } catch (e) { $("say").innerHTML = '<span class="err">' + esc(e.message) + "</span>"; }
  busy = false; $("hero").removeAttribute("aria-busy"); $("go").disabled = false; 
}
const slots = () => T.out.map((o, i) => i).filter(i => isD(T.out[i].written));
function pick() { const s = slots(), w = T.text.replace("-", ""), t = String(Math.abs(truth(T))); if (!s.length) return 0; if (w.length === t.length) for (let i = 0; i < s.length; i++) if (w[i] !== t[i]) return s[i]; return s.length > 1 ? (T.op === "+" && String(T.text).length > Math.max(T.a.length, T.b.length) ? s[1] : s[0]) : s[0]; }

/* the column a written digit stands for: counted from the right, or from the left if the model stopped too early */
const colOf = i => { const s = slots(), t = String(Math.abs(truth(T))).length; return Math.max(s.length, t) - 1 - s.indexOf(i); };
/* what the current written digit should be, column by column */
function column(i = slot) {
  const p = colOf(i), neg = T.op === "-" && +T.b > +T.a, X = neg ? T.b : T.a, Y = neg ? T.a : T.b, x = dig(X, p), y = dig(Y, p), nx = dig(X, p - 1), ny = dig(Y, p - 1), add = T.op === "+", lo = 10 ** p;
  const c = add ? +((X % lo) + (Y % lo) >= lo) : +((X % lo) < (Y % lo)), base = add ? (x || 0) + (y || 0) : (x || 0) - (y || 0), want = ((base + (add ? c : -c)) % 10 + 10) % 10, near = add ? (nx || 0) + (ny || 0) : (nx || 0) - (ny || 0);
  return { p, X, Y, x, y, nx, ny, add, neg, c, base, want, near, has: nx != null || ny != null, lead: x == null && y == null, bare: ((base % 10) + 10) % 10 };
}
const O = () => T.out[slot], at = (l, h, from, to) => { const A = from.att ? from.att[l] : from[l], m = A.length / 14; return A[h * m + to]; };
const place = p => ["units", "tens", "hundreds", "thousands", "ten-thousands", "hundred-thousands"][p];

/* ---------- drawing */
function draw() { if (!T) return; head(); stage(); clocks(); tokens(); codes(); board(); look(); explore(); add(); carry(); write(); }
function head() {
  const t = truth(T), ok = T.text === String(t); $("say").innerHTML = `${esc(T.a)} ${T.op === "-" ? "−" : "+"} ${esc(T.b)}: the model writes <b style="font-weight:800">${esc(T.text.replace("-", "−") || "nothing")}</b>${ok ? ", which is right." : `. The right answer is ${String(t).replace("-", "−")}.`}`;
  const s = slots(); if (!s.includes(slot) && s.length) slot = s[0]; $("slots").innerHTML = s.map(i => `<button data-i="${i}" aria-pressed="${i === slot}">${T.out[i].written}<span style="font-weight:400;margin-left:8px">${place(colOf(i)) || ""}</span></button>`).join("");
}
$("slots").onclick = e => { const b = e.target.closest("button"); if (b) { slot = +b.dataset.i; turned = null; turn = 0; if (slopeFor !== key()) { $("slope").innerHTML = ""; $("tryt").textContent = ""; } draw(); } };
const sumLen = () => T.a.length + 1 + T.b.length;
function stage() {
  const w = $("stage").clientWidth, L = sumLen(), outs = T.out.filter(o => o.written.trim() && (isD(o.written) || /-/.test(o.written))), cells = L + outs.length, gap = Math.max(26, w * .07), u = Math.min(64, (w - gap) / cells), y = Math.min(150, 70 + w * .1), h = Math.min(76, u * 1.25), x0 = (w - gap - u * cells) / 2, X = i => x0 + i * u + u / 2, fs = Math.min(40, u * .72);
  let g = ""; const tile = (cx, s, c, on) => `<g><rect x="${cx - u / 2 + 1.5}" y="${y}" width="${u - 3}" height="${h}" rx="5" fill="${on ? "#10172b" : "#fff"}"/><rect x="${cx - u / 2 + 1.5}" y="${y + h - 5}" width="${u - 3}" height="5" fill="${c}"/><text x="${cx}" y="${y + h / 2 + fs * .34}" text-anchor="middle" font-size="${fs}" style="font-weight:800" fill="${on ? "#fff" : "#10172b"}">${esc(s.replace("-", "−").trim())}</text></g>`;
  const names = T.tokens.slice(0, L), ox = L * u + gap, oi = outs.indexOf(O()), tx = x0 + ox + Math.max(0, oi) * u + u / 2;
  if (O() && oi >= 0) for (const [own, dash, col] of [[["this column"], "", "#10172b"], [["next column"], "6 5", "#d7141a"]]) for (let i = 0; i < L; i++) {
    if (!isD(names[i])) continue; const v = Math.max(...ROLE.filter(r => own.includes(r[2])).map(([l, hd]) => at(l, hd, O(), T.NP + i))); if (v < .15) continue;
    const xs = X(i) + (dash ? 3 : -3), top = Math.max(8, y - 24 - (tx - xs) * .16 - (dash ? 14 : 0)); g += `<path d="M${tx} ${y - 3}C${tx} ${top - 8} ${xs} ${top - 8} ${xs} ${y - 3}" fill="none" stroke="${col}" stroke-width="${1 + 6 * v}" ${dash && `stroke-dasharray="${dash}"`} stroke-linecap="butt" opacity=".9"><title>${esc(names[i])}: ${pct(v)}</title></path>`;
  }
  names.forEach((s, i) => g += tile(X(i), s, i < T.a.length ? "#1b5fc1" : i > T.a.length ? "#00705c" : "#fff")); outs.forEach((o, i) => g += tile(x0 + ox + i * u + u / 2, o.written, o === O() ? "#d7141a" : "#fff", o === O()));
  const ly = y + h + 22; g += `<text x="${x0}" y="${ly}" font-size="14" fill="#10172b">your sum</text><text x="${x0 + ox + outs.length * u}" y="${ly}" text-anchor="end" font-size="14" fill="#10172b">written by the model</text>`;
  $("stage").innerHTML = `<svg viewBox="0 0 ${w} ${ly + 32}" height="${ly + 32}" role="img" aria-label="Where layer 16 looks to write the chosen digit"><g>${g}</g><text x="${x0}" y="${ly + 22}" font-size="14" fill="#10172b" style="font-weight:400">Solid: this column. <tspan fill="#a80d12" style="font-weight:600">Dashed: next column</tspan>, for the carry.</text></svg>`;
}
function face(hours, cx, cy, vals, label, sub) {
  let g = `<circle cx="100" cy="100" r="96" fill="#fff" stroke="#10172b" stroke-width="5"/>`; const N = hours.length, d = (turned || O() || {}).written, pos = (a, r) => [100 + r * Math.sin(a), 100 - r * Math.cos(a)];
  for (let i = 0; i < N * (N < 6 ? 4 : 2); i++) { const a = 2 * Math.PI * i / (N * (N < 6 ? 4 : 2)), big = i % (N < 6 ? 4 : 2) === 0, [x, y] = pos(a, 91), [u, v] = pos(a, big ? 80 : 86); g += `<path d="M${x} ${y}L${u} ${v}" stroke="#10172b" stroke-width="${big ? 5 : 2}"/>`; }
  const labels = hours.map((s, i) => { const [x, y] = pos(2 * Math.PI * i / N, N === 10 ? 66 : 60), on = s.split(", ").includes(d) || (N === 2 && i === d % 2); return `<text x="${x}" y="${y + 6}" text-anchor="middle" font-size="${N === 10 ? 20 : 17}" stroke="#fff" stroke-width="5" stroke-linejoin="round" paint-order="stroke" fill="${on ? "#d7141a" : "#10172b"}" style="font-weight:${on ? 800 : 600}">${s}</text>`; }).join("");
  vals.forEach(([c, s], i) => { const last = i === vals.length - 1, r = Math.min(1.1, Math.hypot(c, s)), a = Math.atan2(s, c), [x, y] = pos(a, 74 * r); g += `<path d="M100 100L${x} ${y}" stroke="${last ? "#d7141a" : "#10172b"}" stroke-width="${last ? 6 : 2}" opacity="${last ? 1 : .18}" stroke-linecap="round"/>` + (last ? `<circle cx="${x}" cy="${y}" r="8" fill="#d7141a"/>` : ""); });
  return `<figure><svg viewBox="0 0 200 200" role="img" aria-label="${label}">${g}${labels}<circle cx="100" cy="100" r="6" fill="#d7141a"/></svg><figcaption>${label}<br><span style="font-weight:400">${sub}</span></figcaption></figure>`;
}
function clocks() {
  const o = turned || O(); if (!o) return; const k = layer - 10, H = o.hands.slice(0, k + 1).slice(-5), h = o.hands[k], P = o.hours[k];
  const wrap = (v, n) => ((v % n) + n) % n, h10 = wrap(Math.atan2(h[1], h[0]) * 10 / (2 * Math.PI), 10), h5 = wrap(Math.atan2(h[3], h[2]) * 5 / (2 * Math.PI), 5);
  $("clocks").innerHTML = face([..."0123456789"], 0, 0, H.map(x => [x[0], x[1]]), "Ten-hour clock", `hand at ${h10.toFixed(1)}`) + face(["0, 5", "1, 6", "2, 7", "3, 8", "4, 9"], 0, 0, H.map(x => [x[2], x[3]]), "Five-hour clock", `hand at ${h5.toFixed(1)}`) + face(["even", "odd"], 0, 0, H.map(x => [x[4], 0]), "Two-hour clock", Math.abs(h[4]) < .3 ? "undecided" : h[4] > 0 ? "even" : "odd");
  const r = P.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).filter((x, i) => !i || x[0] > .1).slice(0, 4); $("lay").textContent = "After layer " + layer; $("layer").value = layer;
  $("reads").innerHTML = `The state now reads as ${r.map(([p, i]) => `<b>${i}</b> (${pct(p)})`).join(", ")}. A long hand is a sure one.${turned ? " The clock is turned." : ""}`;
  document.querySelectorAll("#heat tr[data-l]").forEach(x => x.style.outline = +x.dataset.l === layer ? "2px solid var(--ink)" : "");
}
function stop() { clearInterval(timer); timer = 0; $("play").textContent = "Play layers"; }
$("play").onclick = () => { if (timer) return stop(); layer = 14; clocks(); $("play").textContent = "Pause"; timer = setInterval(() => { if (layer >= 23) return stop(); layer++; clocks(); }, 900); };
$("layer").oninput = e => { stop(); layer = +e.target.value; clocks(); };

function tokens() { const L = T.a.length, f = T.firstSlot; $("toks").innerHTML = T.pre.map((s, i) => `<span>${esc(show(s))}<small>${meta.pre_ids ? meta.pre_ids[i] : ""}</small></span>`).join("") + T.tokens.map((s, i) => `<span class="${i < L ? "A" : i > L && i < sumLen() ? "B" : i > f ? "W" : ""}">${esc(show(s))}<small>${T.ids[i]}</small></span>`).join(""); }
function codes() {
  const L = [...new Set(T.tokens.slice(0, sumLen()))]; $("codes").innerHTML = L.map(s => `<b>${esc(s.replace("-", "−"))}</b><canvas width="896" height="1" role="img" aria-label="Embedding of ${esc(s)}"></canvas>`).join("");
  [...$("codes").querySelectorAll("canvas")].forEach((c, i) => { const r = (isD(L[i]) ? +L[i] : L[i] === "+" ? 10 : 11) * 896, x = c.getContext("2d"), d = x.createImageData(896, 1); for (let j = 0; j < 896; j++) { const v = Math.max(0, Math.min(255, 128 + emb[r + j] * 3)); d.data.set([v, v, v, 255], j * 4); } x.putImageData(d, 0, 0); });
  const P = meta.plane, m = Math.max(...P.map(p => Math.hypot(...p))), used = new Set(T.tokens.slice(0, sumLen())); let g = `<circle cx="170" cy="150" r="${105}" fill="none" stroke="var(--line)" stroke-width="2"/>`;
  P.forEach(([c, s], i) => { const x = 170 + 125 * s / m, y = 150 - 125 * c / m, on = used.has(String(i)); g += `<circle cx="${x}" cy="${y}" r="${on ? 17 : 14}" fill="${on ? "var(--yel)" : "var(--panel)"}"/><text x="${x}" y="${y + 6}" text-anchor="middle" font-size="17" fill="${on ? "#10172b" : "var(--ink)"}">${i}</text>`; });
  $("plane").innerHTML = `<svg viewBox="0 0 340 300" style="max-width:400px;margin:auto" role="img" aria-label="Ten digit embeddings on a rough ring">${g}</svg>`;
}
function board() {
  const B = T.board, big = +T.b > +T.a, eq = +T.a === +T.b, last = T.b[T.b.length - 1]; $("boardt").textContent = `Tokens can only look back, so the final ${last} of the second number is the first digit that can see the whole sum. Two facts can be read off it. By layer 13 it says “${B[13].minus > .5 ? "subtract" : "add"}” and ${eq ? "has no clear view on which number is larger, since they are equal" : `“the ${B[13].larger > .5 ? "second" : "first"} number is larger”${(B[13].larger > .5) === big ? "" : ", which is wrong"}`}.`;
  $("meters").innerHTML = [["minus", "Is it a subtraction?"], ["larger", "Is the second number larger?"]].map(([k, t]) => `<div><h3 style="margin-top:0">${t}</h3><div class="meter" role="img" aria-label="${t} by layer">${B.map((b, l) => `<i style="height:${Math.max(2, 100 * b[k])}%" title="after layer ${l}: ${pct(b[k])} yes"></i>`).join("")}</div><div class="ends"><span>layer 0</span><span>height: chance of “yes”</span><span>layer 23</span></div></div>`).join("");
  const L = sumLen(), A = T.a.length, d0 = A + 1, d1 = L - 1, rows = [[8, 7, Math.min(d0 + 1, d1)], [9, 11, d0], [10, 2, Math.min(d0 + 1, d1)], [12, 8, d1]].map(([l, h, p]) => [`head ${l}.${h}, from the ${T.tokens[p]}`, l, h, T.promptAtt[p], p]); if (O()) rows.push([`head 14.13, from the answer`, 14, 13, O(), 99]);
  $("gather").innerHTML = grid(rows.map(([n, l, h, f, p]) => [n, "", i => i <= p ? at(l, h, f, T.NP + i) : null, l * 100 + h === 1413 ? 1 : 0]));
}
const shade = (v, c = "--ink") => `background:color-mix(in srgb,var(${c}) ${Math.round(92 * Math.sqrt(v))}%,var(--panel));${v > .3 ? "color:var(--bg)" : ""}`;
function grid(rows) { const L = sumLen(), A = T.a.length; return `<table><tr><th></th>${T.tokens.slice(0, L).map((s, i) => `<th style="font-size:18px;font-weight:800;color:${i < A ? "var(--a)" : i > A ? "var(--b)" : "inherit"}">${esc(s.replace("-", "−"))}</th>`).join("")}<th>elsewhere</th></tr>` + rows.map(([n, sub, f]) => { let rest = 1; const c = Array.from({ length: L }, (_, i) => { const v = f(i); if (v == null) return "<td>·</td>"; rest -= v; return `<td style="${shade(v)}">${v < .01 ? "" : Math.round(v * 100)}</td>`; }).join(""); return `<tr><th scope="row">${esc(n)}${sub ? ` <span style="font-weight:400">${sub}</span>` : ""}</th>${c}<td>${Math.round(100 * Math.max(0, rest))}</td></tr>`; }).join("") + "</table>"; }
function look() {
  const o = O(), c = column(); if (!o) return; const nm = place(c.p);
  $("lookt").textContent = (c.lead ? `This digit has no column of its own in your sum. It is the 1 that the column to its right carries over, so the heads look at the first column.` : `To write the ${nm} digit, layer 16 should bring ${[c.x, c.y].filter(v => v != null).join(" and ")} from this column${c.has ? `, and ${[c.nx, c.ny].filter(v => v != null).join(" and ")} from the next one to see if it ${c.add ? "carries" : "borrows"}` : ". There is no column to the right, so the two next-column heads mostly rest on the first token"}.`) + " The numbers are percent of each head’s attention.";
  $("heads").innerHTML = grid(ROLE.map(([l, h, r]) => [`head ${l}.${h}`, r, i => at(l, h, o, T.NP + i)]));
}
function explore() { const X = $("xp"), old = X.value; X.innerHTML = T.tokens.map((s, i) => `<option value="${i}">${i + 1}: ${esc(show(s))}${i >= T.firstSlot ? " (writes " + esc(show((T.out[i - T.firstSlot] || {}).written || "")) + ")" : ""}</option>`).join(""); X.value = old && +old < T.tokens.length && X.dataset.k === key0() ? old : O() ? O().at : 0; X.dataset.k = key0(); xdraw(); }
const key0 = () => T.a + T.op + T.b + slot;
function xdraw() {
  const l = +$("xl").value, h = +$("xh").value, p = +$("xp").value, f = p < T.firstSlot ? T.promptAtt[p] : (T.out[p - T.firstSlot] || {}).att; if (!f) return $("xbars").innerHTML = '<p class="note">Nothing is written from this place.</p>'; const A = f[l], m = A.length / 14, names = [...T.pre, ...T.tokens];
  $("xbars").innerHTML = Array.from({ length: m }, (_, i) => [A[h * m + i], i]).sort((a, b) => b[0] - a[0]).slice(0, 6).map(([v, i]) => `<div class="row"><span><b>${esc(show(names[i]))}</b> <small>${i < T.NP ? "start" : i - T.NP < T.a.length ? "1st number" : i - T.NP > T.a.length && i - T.NP < sumLen() ? "2nd number" : ""}</small></span><i style="width:${100 * v}%"></i><span>${pct(v)}</span></div>`).join("");
}
$("xl").innerHTML = Array.from({ length: 24 }, (_, i) => `<option>${i}</option>`).join(""); $("xh").innerHTML = Array.from({ length: 14 }, (_, i) => `<option>${i}</option>`).join(""); $("xl").value = 16; $("xh").value = 8; $("xl").onchange = $("xh").onchange = $("xp").onchange = xdraw;

function add() {
  const o = O(), c = column(); if (!o) return; const w = +o.written, op = c.add ? "+" : "−";
  $("addt").textContent = c.lead ? "This is the carried 1. The clocks belong to the digits after it, so pick one of those to see an addition." : (c.x == null || c.y == null ? `Only one number has a digit here, ${c.x ?? c.y}. ` : `${c.x} ${op} ${c.y} = ${String(c.base).replace("-", "−")}, so the hand should ${c.base > 9 || c.base < 0 ? "go round to" : "stop at"} ${c.bare}. `) + (c.has ? (c.c ? `The next column ${c.add ? "carries, which moves it on" : "borrows, which moves it back"} to ${c.want}. ` : `The next column does not ${c.add ? "carry" : "borrow"}. `) : "") + (w === c.want ? "" : `The model ends at ${w} instead.`);
  $("heat").innerHTML = `<table><tr><th scope="row">layer</th>${[..."0123456789"].map(d => `<th>${d}</th>`).join("")}</tr>` + o.hours.map((P, i) => i < 4 ? "" : `<tr data-l="${i + 10}"><th scope="row">${i + 10}</th>${P.map((v, d) => `<td class="${i === 13 && d === w ? "on" : ""}" style="${shade(v)}">${v < .01 ? "" : Math.round(v * 100)}</td>`).join("")}</tr>`).join("") + "</table>";
  const f = o.fire; $("fires").innerHTML = [["20.90", "odd or even. In additions it averages about +1 for even digits and −9 for odd ones."], ["21.3665", "a ten-hour wave. In additions it averages +24 at digit 1 and −19 at digit 6."]].map(([k, t]) => `<p><b>Neuron ${k} fires at ${f[k].toFixed(1).replace("-", "−")}</b>: ${t}</p>`).join("");
  $("tv").textContent = (turn > 0 ? "+" : "") + String(turn).replace("-", "−") + " hours"; $("tm").disabled = $("tp").disabled = !ready;
  $("turnt").textContent = turned ? `The model would now write ${turned.written} in place of ${w}. ${isD(turned.written) && (+turned.written - w - turn) % 10 === 0 ? "It moved by exactly that much." : "It did not move by exactly that much this time."}` : `Without a turn it writes ${w}.`; clocks();
}
async function turnBy(m) { turn = (turn + m) % 10; if (!turn) { turned = null; return add(); } const want = turn, k = key(); $("tv").textContent = "…"; const t = await ask({ ...S, given: T.out.slice(0, slot).map(o => o.written), only: true, turn: { slot, m: want } }); if (k !== key() || want !== turn) return; turned = t.out[slot]; layer = 23; add(); }
$("tm").onclick = () => turnBy(-1); $("tp").onclick = () => turnBy(1);

const key = () => [T.a, T.op, T.b, T.space, T.flip, slot].join();
function carry() {
  const c = column(), v = c.add ? "carries" : "borrows"; let t = c.add ? "Whether the next column carries should be a yes or a no. " : "Whether the next column borrows should be a yes or a no. "; t += "The model has a gradual slope instead, so it is unsure when the next column " + (c.add ? "adds up to about ten. " : "comes to about zero. ");
  t += c.lead ? "The digit you picked is the carried 1 itself. Pick a digit further right." : !c.has ? "The digit you picked is in the last column, so nothing can carry into it. Pick a digit further left." : `Next to your digit stand ${c.nx ?? 0} and ${c.ny ?? 0}, which ${c.add ? "add up" : "come"} to ${String(c.near).replace("-", "−")}. ` + (c.near === (c.add ? 9 : 0) ? "That is a tie, the hardest case: only the column after that can decide it." : c.c ? `It ${v}.` : `It does not ${c.add ? "carry" : "borrow"}.`);
  $("carryt").textContent = t; $("try").disabled = !ready || !c.has || c.lead || running;
}
let running = false;
$("try").onclick = async () => {
  const c = column(), k = key(), inA = (c.neg ? c.ny : c.nx) != null, num = inA ? T.a : T.b, i = num.length - c.p, pts = [], given = T.out.slice(0, slot).map(o => o.written), hi = c.add ? (c.base + 1) % 10 : (c.base + 9) % 10, varX = inA !== c.neg; running = true; $("try").disabled = true; slopeFor = k;
  try { for (let t = 0; t < 10; t++) {
    if (i === 0 && t === 0 && num.length > 1) continue; $("tryt").textContent = `Running ${t + 1} of 10`; const s = num.slice(0, i) + t + num.slice(i + 1), q = { ...S, [inA ? "a" : "b"]: +s }; const r = await ask({ ...q, given, only: true }); if (k !== key()) return;
    const X = c.neg ? q.b : q.a, Y = c.neg ? q.a : q.b, lo = 10 ** c.p, dg = r.out[slot].digits, near = c.add ? t + (varX ? c.ny || 0 : c.nx || 0) : varX ? t - (c.ny || 0) : (c.nx || 0) - t;
    pts.push({ near, p: dg[hi] / (dg[hi] + dg[c.bare] || 1), yes: c.add ? (X % lo) + (Y % lo) >= lo : (X % lo) < (Y % lo), sum: `${q.a} ${T.op === "-" ? "−" : "+"} ${q.b}`, me: s === num }); slope(pts, c);
  } $("tryt").textContent = "Each dot is a real run. The grey steps are the right answers."; } catch (e) { $("tryt").textContent = e.message; } finally { running = false; carry(); }
};
let lastSlope = null;
function slope(pts, c) {
  lastSlope = [pts, c]; const w = $("slope").clientWidth || 600, h = 260, l = 46, r = 12, b = 48, t = 14, P = [...pts].sort((x, y) => x.near - y.near), lo = Math.min(...P.map(p => p.near)) - .5, hi = Math.max(...P.map(p => p.near), lo + 9.5) + .5, X = v => l + (v - lo) / (hi - lo) * (w - l - r), Y = v => t + (1 - v) * (h - t - b); let g = [0, .5, 1].map(v => `<path d="M${l} ${Y(v)}H${w - r}" stroke="var(--line)"/><text x="${l - 8}" y="${Y(v) + 5}" text-anchor="end" font-size="13" fill="var(--soft)">${v * 100}%</text>`).join("");
  P.forEach(p => { g += `<path d="M${X(p.near - .42)} ${Y(+p.yes)}H${X(p.near + .42)}" stroke="var(--soft)" stroke-width="5" opacity=".45"/><text x="${X(p.near)}" y="${h - 26}" text-anchor="middle" font-size="14" fill="var(--ink)">${String(p.near).replace("-", "−")}</text>`; });
  g += `<path d="M${P.map(p => X(p.near) + " " + Y(p.p)).join("L")}" fill="none" stroke="var(--red)" stroke-width="2"/>` + P.map(p => `<circle cx="${X(p.near)}" cy="${Y(p.p)}" r="${p.me ? 9 : 5}" fill="var(--red)" stroke="var(--bg)" stroke-width="2"><title>${p.sum}: ${pct(p.p)}</title></circle>`).join("") + `<text x="${(l + w) / 2}" y="${h - 5}" text-anchor="middle" font-size="14" fill="var(--soft)">what the next column ${c.add ? "adds up to" : "comes to"} (your sum: the big dot)</text>`;
  $("slope").innerHTML = `<p style="margin:0 0 4px"><b>How much the model believes the next column ${c.add ? "carries" : "borrows"}</b></p><svg height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="Belief in a carry against the next column">${g}</svg>`;
}
function write() {
  const o = O(); if (!o) return; const m = Math.max(...o.scores), mn = Math.min(...o.scores); $("writet").textContent = `The clocks are turned into a score for each digit. The best one is written, joins the text, and the model runs again for the next. Here it writes ${o.written} with ${pct(o.top[0].p)} probability.`;
  $("scores").innerHTML = o.scores.map((s, d) => `<div class="row ${d === +o.written ? "hit" : ""}"><span><b>${d}</b></span><i style="width:${100 * (s - mn) / (m - mn)}%"></i><span>${pct(o.digits[d])}</span></div>`).join("");
  const f = T.out[0], neg = truth(T) < 0, has = /-/.test(T.text); $("minust").textContent = !neg ? "Your sum is not negative, so there is no sign to lose. Try 2615 − 4738." : (has ? `The sign is there now: ${T.text.replace("-", "−")}.${+T.text === truth(T) ? "" : " A digit is wrong, though."}` : `The sign is missing. At the first answer place the model gives “−” only ${pct(f.minus)}.`) + (T.space ? ` Neuron 22.762 fires at ${f.fire["22.762"].toFixed(1).replace("-", "−")} there.` : "");
}
$("space").onchange = $("flip").onchange = () => { S.space = $("space").checked; S.flip = $("flip").checked; go(); };

/* ---------- start */
$("chips").innerHTML = PRE.map(s => `<button type="button">${s.replace("-", "−")}</button>`).join("");
function submit(s) { const r = parse(s); if (typeof r === "string") { $("say").innerHTML = `<span class="err">${esc(r)}</span>`; return; } Object.assign(S, r); $("q").value = `${r.a} ${r.op === "-" ? "−" : "+"} ${r.b}`; if (ready) go(); else if (r.a + r.op + r.b !== T.a + T.op + T.b) $("say").textContent = "Your sum runs as soon as the model copy has loaded."; }
$("chips").onclick = e => { const b = e.target.closest("button"); if (b && !busy) submit(b.textContent); };
$("f").onsubmit = e => { e.preventDefault(); if (!busy) submit($("q").value); };
let meta0; const ro = new ResizeObserver(() => { if (T) { stage(); if (lastSlope && $("slope").innerHTML) slope(...lastSlope); } }); ro.observe($("stage"));
async function start(d) {
  if (d && d.S) { Object.assign(S, d.S); $("q").value = d.q || $("q").value; $("space").checked = S.space; $("flip").checked = S.flip; }
  const f = await (await fetch("first.json")).json(); meta0 = meta = f.meta; emb = f.emb; T = f.trace; slot = pick(); const k = meta.check;
  $("copy").textContent = `The full model is too big for a web page. This copy keeps all 24 layers and 336 heads but shrinks everything between them, from 494 to ${f.params} million numbers, and is fitted to follow the full model’s answers, attention and inner state. On ${(k.new || k.n).toLocaleString("en")} sums that it had not seen before it wrote the same answer as the full model ${(100 * (k.same_new || k.same)).toFixed(0)}% of the time${k["up to 2 digits"] ? ` (${(100 * k["up to 2 digits"]).toFixed(0)}% for random sums of one or two digits)` : ""}. A single attention number can be off by a few percent.`;
  draw(); if (W) W.postMessage({ load: { meta: "model.json", parts: f.parts } });
}
const hot = window.claude && window.claude.hot; if (hot && hot.snapshot) hot.snapshot(() => ({ S, q: $("q").value })); if (hot && hot.ready) hot.ready(d => start(d).catch(e => fail(e.message))); else start(hot && hot.data).catch(e => fail(e.message));
}
