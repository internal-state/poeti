/*
 * poeti.js - Zero-dependency pure-JavaScript inference engine for Poeti (~600K Transformer).
 * Runs 100% locally in any browser (offline-capable, no server, no API).
 */

function f16ToF32(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x03ff;
  if (e === 0) return f === 0 ? s * 0 : s * Math.pow(2, -24) * f;
  if (e === 31) return f === 0 ? s * Infinity : NaN;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

class PoetiTokenizer {
  constructor(json) {
    this.vocabSize = json.vocab_size;
    this.bosId = json.bos_id;
    this.eosId = json.eos_id;
    this.padId = json.pad_id;
    this.replyId = json.reply_id !== undefined ? json.reply_id : null;
    this.userId = json.user_id !== undefined ? json.user_id : null;
    this.vocab = json.vocab;
    this.idToBytes = json.id_to_bytes.map((arr) => new Uint8Array(arr));
    this.ranks = new Map();
    for (let i = 0; i < json.merges.length; i++) {
      const [a, b] = json.merges[i];
      this.ranks.set(a + "\u0000" + b, i);
    }

    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n++);
      }
    }
    this.b2u = new Array(256);
    for (let i = 0; i < bs.length; i++) {
      this.b2u[bs[i]] = String.fromCharCode(cs[i]);
    }
    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder("utf-8", { fatal: false, ignoreBOM: true });
  }

  encode(text) {
    if (!text) return [];
    const chunks =
      text.match(/'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g) || [text];
    const ids = [];
    for (const ch of chunks) {
      const bytes = this.encoder.encode(ch);
      let word = Array.from(bytes, (b) => this.b2u[b]);
      while (word.length > 1) {
        let bestRank = Infinity;
        let bestA = null;
        let bestB = null;
        for (let i = 0; i < word.length - 1; i++) {
          const r = this.ranks.get(word[i] + "\u0000" + word[i + 1]);
          if (r !== undefined && r < bestRank) {
            bestRank = r;
            bestA = word[i];
            bestB = word[i + 1];
          }
        }
        if (bestA === null) break;
        const merged = bestA + bestB;
        const next = [];
        let i = 0;
        while (i < word.length) {
          if (i < word.length - 1 && word[i] === bestA && word[i + 1] === bestB) {
            next.push(merged);
            i += 2;
          } else {
            next.push(word[i]);
            i += 1;
          }
        }
        word = next;
      }
      for (const tok of word) {
        const id = this.vocab[tok];
        if (id !== undefined) ids.push(id);
      }
    }
    return ids;
  }

  decode(ids) {
    let total = 0;
    for (const id of ids) {
      if (id >= 0 && id < this.vocabSize) total += this.idToBytes[id].length;
    }
    const buf = new Uint8Array(total);
    let offset = 0;
    for (const id of ids) {
      if (id >= 0 && id < this.vocabSize) {
        const b = this.idToBytes[id];
        buf.set(b, offset);
        offset += b.length;
      }
    }
    return this.decoder.decode(buf);
  }
}

export class PoetiModel {
  static async load(weightsUrl, tokenizerUrl) {
    const [wRes, tRes] = await Promise.all([fetch(weightsUrl), fetch(tokenizerUrl)]);
    if (!wRes.ok) throw new Error(`Could not load weights (${wRes.status})`);
    if (!tRes.ok) throw new Error(`Could not load tokenizer (${tRes.status})`);
    const [buf, tokJson] = await Promise.all([wRes.arrayBuffer(), tRes.json()]);
    return new PoetiModel(buf, tokJson);
  }

  constructor(buffer, tokJson) {
    this.tok = new PoetiTokenizer(tokJson);
    if (buffer.byteLength < 40) throw new Error("Poeti binary file is truncated (header incomplete)");
    const dv = new DataView(buffer);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== "POET") throw new Error("Invalid Poeti binary header");

    const version = dv.getUint32(4, true);
    const quant = dv.getUint32(8, true);
    if (version !== 1 || quant !== 16) throw new Error(`Unsupported Poeti format v${version} q${quant}`);

    this.vocabSize = dv.getUint32(12, true);
    this.nLayer = dv.getUint32(16, true);
    this.nHead = dv.getUint32(20, true);
    this.dModel = dv.getUint32(24, true);
    this.dFf = dv.getUint32(28, true);
    this.maxSeqLen = dv.getUint32(32, true);
    this.ropeTheta = dv.getFloat32(36, true);

    if (
      this.vocabSize < 1 || this.vocabSize > 262144 ||
      this.nLayer < 1 || this.nLayer > 256 ||
      this.nHead < 1 || this.nHead > 256 ||
      this.dModel < 2 || this.dModel > 16384 ||
      this.dFf < 1 || this.dFf > 65536 ||
      this.maxSeqLen < 1 || this.maxSeqLen > 32768 ||
      (this.dModel % this.nHead) !== 0 ||
      ((this.dModel / this.nHead) % 2) !== 0 ||
      !Number.isFinite(this.ropeTheta) || this.ropeTheta <= 0
    ) {
      throw new Error("Invalid Poeti model dimensions in header");
    }
    this.headDim = this.dModel / this.nHead;

    const V = this.vocabSize, L = this.nLayer, D = this.dModel, F = this.dFf, T = this.maxSeqLen;
    const expectedElems = V * D + L * (2 * D + 4 * D * D + 3 * F * D) + D;
    const expectedBytes = 40 + expectedElems * 2;
    if (buffer.byteLength !== expectedBytes) {
      throw new Error(`Invalid Poeti binary size (expected ${expectedBytes} bytes, got ${buffer.byteLength})`);
    }

    const u16 = new Uint16Array(buffer, 40, expectedElems);
    let cursor = 0;
    const take = (n) => {
      if (cursor + n > u16.length) throw new Error("Unexpected end of Poeti weights");
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = f16ToF32(u16[cursor++]);
      return out;
    };

    this.tokEmb = take(V * D);
    this.layers = [];
    for (let l = 0; l < L; l++) {
      this.layers.push({
        norm1: take(D),
        wq: take(D * D),
        wk: take(D * D),
        wv: take(D * D),
        wo: take(D * D),
        norm2: take(D),
        wGate: take(F * D),
        wUp: take(F * D),
        wDown: take(D * F),
      });
    }
    this.normF = take(D);

    this.keyCache = new Float32Array(L * T * D);
    this.valCache = new Float32Array(L * T * D);
    this.x = new Float32Array(D);
    this.xb = new Float32Array(D);
    this.xb2 = new Float32Array(D);
    this.q = new Float32Array(D);
    this.att = new Float32Array(this.nHead * T);
    this.hb = new Float32Array(F);
    this.hb2 = new Float32Array(F);
    this.logits = new Float32Array(V);
    this.history = [];
  }

  _rmsnorm(out, x, w) {
    let ss = 0;
    for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const scale = 1 / Math.sqrt(ss / x.length + 1e-6);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * scale * w[i];
  }

  _matmul(out, x, w, rows, cols) {
    for (let r = 0; r < rows; r++) {
      let acc = 0;
      const off = r * cols;
      for (let j = 0; j < cols; j++) acc += w[off + j] * x[j];
      out[r] = acc;
    }
  }

  forward(token, pos) {
    if (token < 0 || token >= this.vocabSize || pos < 0 || pos >= this.maxSeqLen) {
      throw new RangeError(`forward out of range: token=${token}, pos=${pos}`);
    }
    const D = this.dModel, F = this.dFf, H = this.nHead, HD = this.headDim, T = this.maxSeqLen;
    this.x.set(this.tokEmb.subarray(token * D, (token + 1) * D));

    for (let l = 0; l < this.nLayer; l++) {
      const lay = this.layers[l];
      this._rmsnorm(this.xb, this.x, lay.norm1);

      const loff = l * T * D;
      const kOff = loff + pos * D;
      const kView = this.keyCache.subarray(kOff, kOff + D);
      const vView = this.valCache.subarray(kOff, kOff + D);

      this._matmul(this.q, this.xb, lay.wq, D, D);
      this._matmul(kView, this.xb, lay.wk, D, D);
      this._matmul(vView, this.xb, lay.wv, D, D);

      for (let h = 0; h < H; h++) {
        const hOff = h * HD;
        for (let i = 0; i < HD; i += 2) {
          const freq = pos / Math.pow(this.ropeTheta, i / HD);
          const fcr = Math.cos(freq);
          const fci = Math.sin(freq);
          const q0 = this.q[hOff + i], q1 = this.q[hOff + i + 1];
          this.q[hOff + i] = q0 * fcr - q1 * fci;
          this.q[hOff + i + 1] = q0 * fci + q1 * fcr;
          const k0 = kView[hOff + i], k1 = kView[hOff + i + 1];
          kView[hOff + i] = k0 * fcr - k1 * fci;
          kView[hOff + i + 1] = k0 * fci + k1 * fcr;
        }
      }

      const invSqrt = 1 / Math.sqrt(HD);
      for (let h = 0; h < H; h++) {
        const hOff = h * HD;
        const aOff = h * T;
        let maxS = -Infinity;
        for (let t = 0; t <= pos; t++) {
          const ktOff = loff + t * D + hOff;
          let s = 0;
          for (let i = 0; i < HD; i++) s += this.q[hOff + i] * this.keyCache[ktOff + i];
          s *= invSqrt;
          this.att[aOff + t] = s;
          if (s > maxS) maxS = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) {
          const e = Math.exp(this.att[aOff + t] - maxS);
          this.att[aOff + t] = e;
          sum += e;
        }
        const invSum = 1 / sum;
        for (let i = 0; i < HD; i++) this.xb[hOff + i] = 0;
        for (let t = 0; t <= pos; t++) {
          const a = this.att[aOff + t] * invSum;
          const vtOff = loff + t * D + hOff;
          for (let i = 0; i < HD; i++) this.xb[hOff + i] += a * this.valCache[vtOff + i];
        }
      }

      this._matmul(this.xb2, this.xb, lay.wo, D, D);
      for (let i = 0; i < D; i++) this.x[i] += this.xb2[i];

      this._rmsnorm(this.xb, this.x, lay.norm2);
      this._matmul(this.hb, this.xb, lay.wGate, F, D);
      this._matmul(this.hb2, this.xb, lay.wUp, F, D);
      for (let i = 0; i < F; i++) {
        const g = this.hb[i];
        this.hb[i] = (g / (1 + Math.exp(-g))) * this.hb2[i];
      }
      this._matmul(this.xb, this.hb, lay.wDown, D, F);
      for (let i = 0; i < D; i++) this.x[i] += this.xb[i];
    }

    this._rmsnorm(this.xb, this.x, this.normF);
    this._matmul(this.logits, this.xb, this.tokEmb, this.vocabSize, D);
    return this.logits;
  }

  sampleNext(recentIds, temperature = 0.58, minP = 0.12, topK = 28, repPen = 1.16) {
    const V = this.vocabSize;
    const arr = new Float32Array(this.logits);
    arr[this.tok.bosId] = -1e30;
    arr[this.tok.padId] = -1e30;
    if (this.tok.replyId !== null) arr[this.tok.replyId] = -1e30;
    if (this.tok.userId !== null) arr[this.tok.userId] = -1e30;

    if (recentIds.length > 0 && this.tok.decode(recentIds.slice(-2)).trim().toLowerCase().endsWith("co")) {
      const ckId = this.tok.vocab["ck"];
      if (ckId !== undefined) arr[ckId] = -1e30;
    }

    if (repPen !== 1.0 && recentIds.length > 0) {
      const seen = new Set(recentIds.slice(-48));
      for (const tid of seen) {
        if (tid === this.tok.bosId || tid === this.tok.eosId || tid === this.tok.padId || tid === this.tok.replyId || tid === this.tok.userId) continue;
        arr[tid] = arr[tid] > 0 ? arr[tid] / repPen : arr[tid] * repPen;
      }
    }

    const pairs = new Array(V);
    for (let i = 0; i < V; i++) pairs[i] = [arr[i] / temperature, i];
    pairs.sort((a, b) => b[0] - a[0]);
    const sliced = topK > 0 ? pairs.slice(0, topK) : pairs;

    const maxV = sliced[0][0];
    let sum = 0;
    const probs = sliced.map(([v, idx]) => {
      const e = Math.exp(v - maxV);
      sum += e;
      return [e, idx];
    });
    for (const p of probs) p[0] /= sum;

    const thresh = probs[0][0] * minP;
    const kept = probs.filter(([p]) => p >= thresh);
    const pool = kept.length > 0 ? kept : [probs[0]];
    let total = 0;
    for (const p of pool) total += p[0];
    let r = Math.random() * total;
    for (const [p, idx] of pool) {
      r -= p;
      if (r <= 0) return idx;
    }
    return pool[pool.length - 1][1];
  }

  async *compose(seedText = "", { signal = null, paceMs = 24 } = {}) {
    if (this.maxSeqLen < 2) {
      yield { text: "", done: true };
      return;
    }
    const trimmed = seedText.trim();
    const userIds = trimmed ? this.tok.encode(trimmed).slice(0, 48) : [];
    const hasReply = this.tok.replyId !== null;
    const maxUser = Math.max(0, this.maxSeqLen - (hasReply ? 3 : 2));
    const promptIds = hasReply
      ? [this.tok.bosId, ...userIds.slice(0, maxUser), this.tok.replyId]
      : [this.tok.bosId, ...userIds.slice(0, maxUser)];
    const capped = promptIds.slice(0, Math.max(1, this.maxSeqLen - 1));
    const replyStart = hasReply ? capped.length : 1;
    for (let pos = 0; pos < capped.length; pos++) {
      this.forward(capped[pos], pos);
    }
    const generated = capped.slice();
    let prevText = this.tok.decode(generated.slice(replyStart));
    if (!hasReply && seedText) yield { text: prevText, done: false };

    for (let pos = capped.length; pos < this.maxSeqLen - 1; pos++) {
      if (signal && signal.aborted) return;
      const nextId = this.sampleNext(generated.slice(replyStart));
      if (nextId === this.tok.eosId) break;
      generated.push(nextId);
      const fullText = this.tok.decode(generated.slice(replyStart));
      if (fullText !== prevText) {
        prevText = fullText;
        yield { text: fullText, done: false };
      }
      this.forward(nextId, pos);
      if (paceMs > 0) {
        await new Promise((r) => setTimeout(r, paceMs));
      }
    }
    const finalPoem = prevText.trim();
    if (trimmed) {
      this.history = [[trimmed, finalPoem]];
    } else {
      this.history = [];
    }
    yield { text: finalPoem, done: true };
  }
}
