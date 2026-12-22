/* The small copy of Qwen2.5-0.5B (made by ../shrink.py and ../export.py), run in plain JavaScript.
   As a worker:  postMessage({id, a, op, b, space, flip, turn: {slot, m}, given})  ->  {id, trace}
   In node or a page:  const net = Arith.load(meta, buffer); Arith.run(net, question)                                   */
const Arith = (() => {
  const LAYERS = 24, HEADS = 14, HD = 64, DIM = 896, FIRST_READ = 10;
  const MUL = "AGFzbQEAAAABCwFgB39/f39/f38AAg8BA2VudgZtZW1vcnkCAAIDAgEABAUBcAEBAQYIAX8BQYCIBAsHBwEDbXVsAAAKpAgBoQgDA38GewN9AkAgBUEBSA0AAkAgBkEBSA0AQQAhBwNAIAIhCEEAIQn9DAAAAAAAAAAAAAAAAAAAAAAiCiELIAohDCAKIQ0DQCAKIAhBMGr9AAAAIAAgCWr9AAAAIg79iAEiD/2oAf36Af3mAf3kASEKIAsgCEEgav0AAAAgD/2nAf36Af3mAf3kASELIAwgCEEQav0AAAAgDv2HASIO/agB/foB/eYB/eQBIQwgDSAI/QAAACAO/acB/foB/eYB/eQBIQ0gCEHAAGohCCAJQRBqIgkgBkgNAAsgDSAM/eQBIAsgCv3kAf3kASIK/R8DIAr9HwIgCv0fACAK/R8BkpKSIRAgASAHQQJ0IghqKgIAIRECQAJAIARFDQAgBCAIaioCACESDAELQwAAAAAhEgsgAyAIaiAQIBGUIBKSOAIAIAAgBmohACAHQQFqIgcgBUcNAAwCCwsCQCAERQ0AQQAhBwJAIAVBCEkNACADIAFrQRBJDQAgAyAEa0EQSQ0AIAVB/P///wdxIgchBiADIQggBCEJIAEhAANAIAggAP0AAgD9DAAAAAAAAAAAAAAAAAAAAAD95gEgCf0AAgD95AH9CwIAIAhBEGohCCAJQRBqIQkgAEEQaiEAIAZBfGoiBg0ACyAHIAVGDQILIAchCAJAIAVBAXFFDQAgAyAHQQJ0IghqIAEgCGoqAgBDAAAAAJQgBCAIaioCAJI4AgAgB0EBciEICyAHIAVBf2pGDQEgBSAIayEGIAEgCEECdCIAaiEIIAQgAGohCSADIABqIQADQCAAIAgqAgBDAAAAAJQgCSoCAJI4AgAgAEEEaiAIQQRqKgIAQwAAAACUIAlBBGoqAgCSOAIAIAhBCGohCCAJQQhqIQkgAEEIaiEAIAZBfmoiBg0ADAILC0EAIQYCQCAFQQRJDQAgAyABa0EQSQ0AIAVB/P///wdxIgYhACADIQggASEJA0AgCCAJ/QACAP0MAAAAAAAAAAAAAAAAAAAAACIK/eYBIAr95AH9CwIAIAhBEGohCCAJQRBqIQkgAEF8aiIADQALIAYgBUYNAQsgBiEHAkAgBUEDcSIARQ0AIAYgAGohByABIAZBAnQiCWohCCADIAlqIQkDQCAJIAgqAgBDAAAAAJRDAAAAAJI4AgAgCEEEaiEIIAlBBGohCSAAQX9qIgANAAsLIAYgBWtBfEsNACAHQQJ0IQAgBSAHayEGA0AgAyAAaiIIIAEgAGoiCSoCAEMAAAAAlEMAAAAAkjgCACAIQQRqIAlBBGoqAgBDAAAAAJRDAAAAAJI4AgAgCEEIaiAJQQhqKgIAQwAAAACUQwAAAACSOAIAIAhBDGogCUEMaioCAEMAAAAAlEMAAAAAkjgCACABQRBqIQEgA0EQaiEDIAZBfGoiBg0ACwsL";   // mul.c, compiled
  const silu = x => x / (1 + Math.exp(-x));

  /* Puts the weights in WebAssembly memory, where the 8-bit rows are multiplied directly. Without WebAssembly: plain arrays, about five times slower. */
  function wasm(meta, buf) {
    const base = 1 << 17, work = base + ((buf.byteLength + 15) & ~15), mem = new WebAssembly.Memory({ initial: Math.ceil((work + 65536) / 65536) });
    const fn = new WebAssembly.Instance(new WebAssembly.Module(Uint8Array.from(atob(MUL), c => c.charCodeAt(0))), { env: { memory: mem } }).exports.mul;
    new Uint8Array(mem.buffer).set(new Uint8Array(buf), base); return { fn, base, buf: mem.buffer, x: new Float32Array(mem.buffer, work, 4096), out: new Float32Array(mem.buffer, work + 16384, 4096) };
  }

  function load(meta, buf, plain) {
    const t = {}; let W = null;
    if (!plain) try { W = wasm(meta, buf); buf = W.buf; } catch (e) { }
    const base = W ? W.base : 0;
    for (const [k, d] of Object.entries(meta.tensors)) {
      const n = d.shape.reduce((a, b) => a * b, 1);
      t[k] = d.type === "i8" ? new Int8Array(buf, base + d.at, n) : new Float32Array(buf, base + d.at, n);
    }
    const w = {};                                             // 8-bit rows back to numbers
    for (const k in t) {
      if (k.endsWith(".s")) continue;
      if (!t[k + ".s"]) { w[k] = t[k]; continue; }
      if (W) { const m = meta.tensors[k]; w[k] = { W, at: base + m.at, s: base + meta.tensors[k + ".s"].at, rows: m.shape[0], cols: m.shape[1] }; continue; }
      const s = t[k + ".s"], q = t[k], c = q.length / s.length, f = new Float32Array(q.length);
      for (let r = 0, i = 0; r < s.length; r++) for (let j = 0; j < c; j++, i++) f[i] = q[i] * s[r];
      w[k] = f;
    }
    const lut = Object.fromEntries(meta.tokens.map((s, i) => [s, i]));
    const inv = Float64Array.from({ length: HD / 2 }, (_, i) => 1 / Math.pow(1e6, 2 * i / HD));
    return { meta, w, lut, inv, R: meta.R, N: meta.N, NP: meta.n_pre, cache: null };
  }

  function mul(W, x, out, bias) {                             // out = W x + bias
    if (W.W) {
      const m = W.W; m.x.set(x); m.fn(W.at, W.s, m.x.byteOffset, m.out.byteOffset, bias ? bias.byteOffset : 0, W.rows, W.cols); out.set(m.out.subarray(0, W.rows)); return out;
    }
    const n = x.length, n4 = n & ~3;
    for (let r = 0, p = 0; r < out.length; r++, p += n) {
      let a = 0, b = 0, c = 0, d = 0, i = 0;
      for (; i < n4; i += 4) { a += W[p + i] * x[i]; b += W[p + i + 1] * x[i + 1]; c += W[p + i + 2] * x[i + 2]; d += W[p + i + 3] * x[i + 3]; }
      for (; i < n; i++) a += W[p + i] * x[i];
      out[r] = a + b + c + d + (bias ? bias[r] : 0);
    }
    return out;
  }
  function norm(z, c, h) {
    let s = 0; for (let i = 0; i < z.length; i++) s += z[i] * z[i];
    const k = Math.sqrt(DIM / (s * c + 1e-6)); for (let i = 0; i < z.length; i++) h[i] = z[i] * k; return h;
  }
  function rope(v, pos, inv) {                                // turns every 64-long piece by its position
    for (let o = 0; o < v.length; o += HD) for (let i = 0; i < 32; i++) {
      const a = pos * inv[i], c = Math.cos(a), s = Math.sin(a), x = v[o + i], y = v[o + i + 32];
      v[o + i] = x * c - y * s; v[o + i + 32] = y * c + x * s;
    }
  }

  function step(net, st, tok, kind, mod) {                    // one more token through all layers
    const { w, R, N, NP } = net, pos = NP + st.toks.length, z = w.emb.slice(tok * R, tok * R + R), h = new Float32Array(R);
    const q = new Float32Array(DIM), k = new Float32Array(2 * HD), v = new Float32Array(2 * HD), mix = new Float32Array(DIM), g = new Float32Array(N), u = new Float32Array(N), o = new Float32Array(R);
    const rec = { tok, kind, att: [], z: [], fire: {} };
    for (let l = 0; l < LAYERS; l++) {
      norm(z, w.norm[2 * l], h); mul(w["q" + l], h, q, w["bq" + l]); mul(w["k" + l], h, k, w["bk" + l]); mul(w["v" + l], h, v, w["bv" + l]);
      rope(q, pos, net.inv); rope(k, pos, net.inv); st.K[l].push(k.slice()); st.V[l].push(v.slice());
      const n = pos + 1, A = new Float32Array(HEADS * n); mix.fill(0);
      for (let hd = 0; hd < HEADS; hd++) {
        const gr = hd < 7 ? 0 : 1, qo = hd * HD; let max = -1e9;
        for (let p = 0; p < n; p++) {
          let s = 0; const K = p < NP ? w.pk : st.K[l][p - NP], ko = p < NP ? ((l * 2 + gr) * NP + p) * HD : gr * HD;
          for (let i = 0; i < HD; i++) s += q[qo + i] * K[ko + i];
          A[hd * n + p] = s / 8; if (s / 8 > max) max = s / 8;
        }
        let sum = 0; for (let p = 0; p < n; p++) sum += (A[hd * n + p] = Math.exp(A[hd * n + p] - max));
        for (let p = 0; p < n; p++) {
          const a = (A[hd * n + p] /= sum); if (a < 1e-7) continue;
          const V = p < NP ? w.pv : st.V[l][p - NP], vo = p < NP ? ((l * 2 + gr) * NP + p) * HD : gr * HD;
          for (let i = 0; i < HD; i++) mix[qo + i] += a * V[vo + i];
        }
      }
      rec.att.push(A); mul(w["o" + l], mix, o); for (let i = 0; i < R; i++) z[i] += o[i];
      norm(z, w.norm[2 * l + 1], h); mul(w["g" + l], h, g); mul(w["u" + l], h, u); for (let i = 0; i < N; i++) g[i] = silu(g[i]) * u[i];
      (net.meta.neurons[l] || []).forEach((name, i) => rec.fire[l + "." + name] = g[i]);
      if (mod.flip && l === 22) g[0] *= -3;                   // neuron 22.762 is kept in place 0
      mul(w["d" + l], g, o); for (let i = 0, t = kind * R; i < R; i++) z[i] += o[i] + w["t" + l][t + i];
      if (mod.turn && l === 21) {                             // move the state from the average of hour h to the average of hour h + m
        const mu = w[mod.op + "mu"], M = w[mod.op + "M"], I = w[mod.op + "inv"], c = new Float32Array(10);
        for (let d = 0; d < 10; d++) for (let i = 0; i < R; i++) c[d] += (z[i] - mu[i]) * I[i * 10 + d];
        for (let d = 0; d < 10; d++) { const e = (d + mod.turn + 10) % 10; for (let i = 0; i < R; i++) z[i] += c[d] * (M[e * R + i] - M[d * R + i]); }
      }
      rec.z.push(z.slice());
    }
    const L = mul(w.out, norm(z, w.norm[48], h), new Float32Array(net.meta.tokens.length)); let m = -1e9; for (const x of L) if (x > m) m = x;
    let s = 0; const P = Array.from(L, x => { const e = Math.exp(x - m); s += e; return e; }); rec.scores = Array.from(L.subarray(0, 10)); rec.p = P.map(x => x / s);
    st.toks.push(rec); return rec;
  }

  const soft = v => { const m = Math.max(...v), e = v.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b); return e.map(x => x / s); };
  function read(M, at, rows, z) {                             // linear reader with a constant in the last column
    const c = z.length + 1; return Array.from({ length: rows }, (_, r) => { let s = M[at + r * c + c - 1]; for (let i = 0; i < z.length; i++) s += M[at + r * c + i] * z[i]; return s; });
  }

  /* given: answer tokens that are fixed in advance; only: stop after them (one reading) */
  function run(net, { a, op, b, space = true, flip = false, turn = null, given = [], only = false }) {
    const { lut, meta, NP, R, w } = net, A = [...String(a)], B = [...String(b)], suf = space ? meta.suffix : meta.suffix.slice(0, -1), SP = meta.suffix[meta.suffix.length - 1];
    const list = [...A.map(s => [s, 0]), [op, op === "+" ? 1 : 2], ...B.map(s => [s, 0]), ...suf.map((s, i) => [s, 3 + i])];
    const kindOf = s => /^\d$/.test(s) ? 12 : s === "-" ? 13 : s === " -" ? 14 : s === "." ? 15 : s === SP ? 11 : 16;
    let st = net.cache; const fresh = () => ({ toks: [], K: Array.from({ length: LAYERS }, () => []), V: Array.from({ length: LAYERS }, () => []), flip });
    if (!st || st.flip !== flip || turn) st = fresh();
    let same = 0; const want = [...list, ...given.map(s => [s, kindOf(s)])];
    while (same < st.toks.length && same < want.length && st.toks[same].tok === lut[want[same][0]] && st.toks[same].kind === want[same][1] && !st.toks[same].turned) same++;
    st.toks.length = same; for (let l = 0; l < LAYERS; l++) { st.K[l].length = same; st.V[l].length = same; }
    const names = want.slice(0, same).map(x => x[0]), out = []; let slot = 0;
    const push = ([s, k]) => { const isSlot = names.length >= list.length - 1, m = turn && isSlot && names.length - (list.length - 1) === turn.slot ? turn.m : 0; const r = step(net, st, lut[s], k, { flip, turn: m, op }); r.turned = !!m; names.push(s); };
    for (const x of want.slice(same)) push(x);
    for (let n = 0; n < 9; n++) {
      const at = list.length - 1 + n; if (at >= st.toks.length) break; const r = st.toks[at], best = r.p.indexOf(Math.max(...r.p)), s = n < given.length ? given[n] : meta.tokens[best];
      const order = r.p.map((p, i) => [p, i]).sort((x, y) => y[0] - x[0]).slice(0, 4).map(([p, i]) => ({ s: meta.tokens[i], p }));
      const hours = [], hands = []; for (let l = FIRST_READ; l < LAYERS; l++) { const j = l - FIRST_READ; hours.push(soft(read(w[op + "digit"], j * 10 * (R + 1), 10, r.z[l]))); hands.push(read(w[op + "clock"], j * 5 * (R + 1), 5, r.z[l])); }
      out.push({ at, written: s, top: order, digits: r.p.slice(0, 10), scores: r.scores, minus: r.p[lut["-"]], hours, hands, fire: r.fire, att: r.att });
      if (only && n === given.length) break;
      if (!/^\d$/.test(s) && s !== "-" && s !== " -" && s !== SP) break;
      if (n >= given.length && n < 8) push([s, kindOf(s)]);
    }
    const last = A.length + B.length, board = []; for (let l = 0; l < LAYERS; l++) { const z = st.toks[last].z[l], sg = x => 1 / (1 + Math.exp(-x)); board.push({ minus: sg(read(w.board_op, l * (R + 1), 1, z)[0]), larger: sg(read(w.board_larger, l * (R + 1), 1, z)[0]) }); }
    if (!turn) net.cache = st;
    return { a: String(a), op, b: String(b), space, flip, turn, pre: meta.pre, tokens: names, kinds: st.toks.map(t => t.kind), ids: st.toks.map(t => meta.ids[t.tok]), firstSlot: list.length - 1, NP, out, board, promptAtt: st.toks.slice(0, list.length).map(t => t.att), text: out.slice(0, -1).map(o => o.written).join("").trim() };
  }
  return { load, run, FIRST_READ };
})();

if (typeof module !== "undefined") module.exports = Arith;
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  let net;
  onmessage = async e => {
    const m = e.data;
    try {
      if (m.load) {
        const meta = await (await fetch(m.load.meta)).json(), parts = [];
        let got = 0;
        for (const f of m.load.parts) { const r = await fetch(f); if (!r.ok) throw Error(f + " " + r.status); const rd = r.body.getReader(); for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; postMessage({ progress: got / meta.bytes }); } }
        const all = new Uint8Array(got); let o = 0; for (const p of parts) { all.set(p, o); o += p.length; }
        net = Arith.load(meta, all.buffer); delete meta.tensors; postMessage({ ready: meta, emb: Array.from(net.w.emb_raw) });
      } else postMessage({ id: m.id, trace: Arith.run(net, m) });
    } catch (err) { postMessage({ id: m.id, error: String(err && err.message || err) }); }
  };
}
