/* node first.js DIR : checks engine.js against DIR/ref.json, writes DIR/first.json (what the page shows before the weights arrive), splits model.bin */
const fs = require("fs"), Arith = require("./engine.js"), D = process.argv[2], J = f => JSON.parse(fs.readFileSync(`${D}/${f}`)), buf = fs.readFileSync(`${D}/model.bin`), meta = J("model.json"), ref = J("ref.json");
const net = Arith.load(meta, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length), process.argv[3] === "plain"); let ok = 0, t = Date.now();
for (const { q, out } of ref.answers) { const r = Arith.run(net, { a: q[0], op: q[1], b: q[2], space: q[3] }), w = r.out.map(o => o.written).join(""); w === out.join("") ? ok++ : console.log("differs", q, w, "|", out.join("")); }
console.log(`same as the Python copy: ${ok} of ${ref.answers.length}, ${((Date.now() - t) / ref.answers.length).toFixed(0)} ms a sum`);
const r = Arith.run(net, { a: 2615, op: "+", b: 4738, given: ["7"], only: true }), o = r.out[1], m = o.att[16].length / 14, gap = (x, y) => Math.max(...x.map((v, i) => Math.abs(v - y[i]))); console.log("largest gap: scores", gap(o.scores, ref.digits).toFixed(4), "attention 16.6", gap([...o.att[16].slice(6 * m, 7 * m)], ref.att16).toFixed(5));
const plain = t => JSON.parse(JSON.stringify(t, (k, v) => v instanceof Float32Array ? Array.from(v, x => +x.toFixed(4)) : typeof v === "number" ? +v.toFixed(4) : v));
const { tensors, ...head } = meta, half = Math.ceil(buf.length / 2), par = Object.entries(tensors).filter(([k]) => !k.endsWith(".s") && !/^[+-]|board|emb_raw/.test(k)).reduce((s, [, d]) => s + d.shape.reduce((a, b) => a * b, 1), 0);
fs.writeFileSync(`${D}/model.0.bin`, buf.subarray(0, half)); fs.writeFileSync(`${D}/model.1.bin`, buf.subarray(half));
fs.writeFileSync(`${D}/first.json`, JSON.stringify({ meta: head, params: Math.round(par / 1e6), parts: ["model.0.bin", "model.1.bin"], emb: Array.from(net.w.emb_raw, x => Math.round(x)), trace: plain(Arith.run(net, { a: 26, op: "+", b: 47 })) }));
console.log("first.json", fs.statSync(`${D}/first.json`).size, "parameters", par);
