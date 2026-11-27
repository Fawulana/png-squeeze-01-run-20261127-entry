// png-squeeze: squeeze a 1280x720 RGBA screenshot into the smallest lossless PNG.
//
// Approach (all original code, Node 22 stdlib only, deterministic, offline):
//   1. Decode the input PNG to RGBA with our own decoder (inflate + unfilter).
//   2. Analyse the image: opaque? grey? how many distinct colours? one
//      transparent key?
//   3. Try every lossless form that can hold it exactly:
//        - palette (colour type 3) when <= 256 colours, in several entry orders
//          (by count, by luminance, by first occurrence, greedy nearest-neighbour),
//          transparent entries first so tRNS stays short;
//        - grey (type 0) / grey+alpha (type 4) when every pixel is grey;
//        - RGB (type 2) with a tRNS key when opaque or single transparent value;
//        - RGBA (type 6) otherwise.
//   4. For each form, screen filter choices per row: fixed 0..4, minimum
//      signed-sum, and fewest distinct byte pairs; each candidate weighed by
//      zlib level 6, as the kit's scale does.
//   5. Compress the winning filtered stream three ways and keep the smallest:
//        - zlib level 9 under several strategies (single shot);
//        - zlib level 9 split into 256 KiB blocks (sync-flush boundaries), so
//          each block gets its own Huffman table;
//        - our own optimal-parsing DEFLATE (hash-chain LZ77 + dynamic-programming
//          optimal parse with a fixed-Huffman cost model, then re-parsed with
//          dynamic Huffman lengths; package-merge length-limited Huffman;
//          256 KiB blocks) — run only for the largest images whose winning
//          filter is adaptive (minsum/pairs/brute), at most three, where it
//          measurably wins, and only used when it is actually smaller.
//   6. The PNG holds only IHDR, PLTE, tRNS, IDAT, IEND, bit depth 8, no interlace.
//   7. One fixed amount of work per image: no clock reads, no environment reads
//      as a source of variation, so two runs write identical bytes.

import { constants, deflateSync, inflateSync, createDeflateRaw } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- CRC-32
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------------------------------------------------------- PNG writer
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------- PNG decoder
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) throw new Error('bytes after IEND');
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) throw new Error(type + ' CRC');
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') ended = true;
  }
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error('inflate length ' + raw.length + ' != ' + expected);
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------- analysis
function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many
    ? null
    : [...counts.keys()].map((c) => {
        const b = new Uint8Array(Uint32Array.of(c).buffer);
        return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
      });
  return { opaque, grey, colours };
}

// The one fully transparent value the image may key by tRNS instead of an alpha channel.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

// ---------------------------------------------------------------- palette forms
function paletteOrder(colours, order, firstSeen) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  if (order === 'nearest') {
    // Greedy nearest-neighbour walk in RGB space from the most frequent colour:
    // neighbouring palette indices then hold similar colours, which the Sub
    // and Paeth filters turn into small bytes.
    const rest = [...colours];
    const out = [];
    let cur = null;
    for (let k = 0; k < colours.length; k++) {
      let bi = 0;
      let bd = Infinity;
      for (let i = 0; i < rest.length; i++) {
        const c = rest[i];
        let d;
        if (cur === null) d = -c.count;
        else {
          const dr = c.rgba[0] - cur.rgba[0];
          const dg = c.rgba[1] - cur.rgba[1];
          const db = c.rgba[2] - cur.rgba[2];
          const da = (c.rgba[3] - cur.rgba[3]) * 2;
          d = dr * dr + dg * dg + db * db + da * da;
        }
        if (d < bd || (d === bd && c.word < rest[bi].word)) {
          bd = d;
          bi = i;
        }
      }
      cur = rest[bi];
      out.push(cur);
      rest.splice(bi, 1);
    }
    // Transparent entries must come first so tRNS is short: stable-partition them.
    const trans = out.filter((c) => c.rgba[3] !== 255).sort((x, y) => x.rgba[3] - y.rgba[3] || x.word - y.word);
    const opaq = out.filter((c) => c.rgba[3] === 255);
    return [...trans, ...opaq];
  }
  return [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    if (order === 'first') return firstSeen.get(x.word) - firstSeen.get(y.word);
    return y.count - x.count || x.word - y.word;
  });
}

function paletteForm(rgba, colours, order, firstSeen) {
  const entries = paletteOrder(colours, order, firstSeen);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

// ---------------------------------------------------------------- filters
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

// Filter every row of `samples` by `choice` into `raw` (reused when sized right).
function filtered(samples, width, height, bpp, choice, raw) {
  const stride = width * bpp;
  const size = height * (stride + 1);
  if (raw === undefined || raw.length !== size) raw = new Uint8Array(size);
  const trial = Array.from({ length: 5 }, (_, t) => {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    return row;
  });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    // Per-row brute force: each of the five filters weighed by a real deflate
    // of the row after the 32 KiB written before it.
    const before = choice === 'brute' ? raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at) : null;
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else cost = deflateSync(trial[t], before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before }).length;
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// ---------------------------------------------------------------- forms
const SCREEN = Object.freeze({ level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    const u32 = wordsOf(rgba);
    const firstSeen = new Map();
    for (let i = 0; i < u32.length; i++) if (!firstSeen.has(u32[i])) firstSeen.set(u32[i], i);
    for (const order of ['count', 'luminance', 'first', 'nearest']) {
      const p = paletteForm(rgba, colours, order, firstSeen);
      forms.push({
        colourType: 3,
        bpp: 1,
        samples: p.indices,
        plte: p.plte,
        trns: p.trns,
        filters: order === 'count' ? [0, 'minsum'] : [0, 'minsum', 'pairs', 'brute'],
      });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [0, 1, 2, 3, 4, 'minsum', 'pairs', 'brute'] });
  return forms;
}

const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------- optimal-parsing DEFLATE
// Hash-chain LZ77 + dynamic-programming optimal parse (fixed-Huffman cost
// model, then re-parsed with dynamic Huffman lengths), package-merge
// length-limited Huffman, 256 KiB blocks. Deterministic: fixed work, no clock.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_STEPS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];

function lenCodeOf(len) {
  for (let c = 28; c >= 0; c--) if (len >= LEN_BASE[c]) return c;
  return 0;
}
function distCodeOf(d) {
  for (let c = 29; c >= 0; c--) if (d >= DIST_BASE[c]) return c;
  return 0;
}

const FIXED_LITLEN = new Uint8Array(288);
for (let i = 0; i < 288; i++) FIXED_LITLEN[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;

// Length-limited Huffman code lengths by package-merge (Larmore-Przytycka).
function huffmanLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const leaves = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) leaves.push(i);
  if (leaves.length === 0) return lengths;
  if (leaves.length === 1) {
    lengths[leaves[0]] = 1;
    for (let i = 0; i < n; i++) if (lengths[i] === 0) { lengths[i] = 1; break; }
    return lengths;
  }
  const leafNodes = leaves.map((s) => ({ w: freq[s], sym: s })).sort((a, b) => a.w - b.w || a.sym - b.sym);
  const m = leafNodes.length;
  const keep = 2 * m - 2;
  let cur = leafNodes;
  for (let round = 1; round < maxBits; round++) {
    const packaged = [];
    for (let i = 0; i + 1 < cur.length; i += 2) packaged.push({ w: cur[i].w + cur[i + 1].w, l: cur[i], r: cur[i + 1] });
    if (cur.length % 2 === 1) packaged.push(cur[cur.length - 1]);
    packaged.sort((a, b) => a.w - b.w);
    const merged = [];
    let a = 0, b = 0;
    while (merged.length < keep && (a < packaged.length || b < leafNodes.length)) {
      if (b >= leafNodes.length || (a < packaged.length && packaged[a].w <= leafNodes[b].w)) merged.push(packaged[a++]);
      else merged.push(leafNodes[b++]);
    }
    cur = merged;
  }
  const count = (node) => {
    if (node.sym !== undefined) lengths[node.sym]++;
    else { count(node.l); count(node.r); }
  };
  for (const node of cur) count(node);
  return lengths;
}

function canonicalCodes(lengths) {
  const n = lengths.length;
  const codes = new Uint32Array(n);
  const blCount = new Int32Array(16);
  for (let i = 0; i < n; i++) blCount[lengths[i]]++;
  blCount[0] = 0;
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits < 16; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  for (let i = 0; i < n; i++) {
    const len = lengths[i];
    if (len !== 0) codes[i] = nextCode[len]++;
  }
  return codes;
}

// Huffman codes pack most-significant bit first (RFC 1951); the bit writer
// packs integers least-significant bit first: reverse a code's bits.
function revBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) r = (r << 1) | ((code >> i) & 1);
  return r;
}

class BitWriter {
  constructor() { this.bytes = []; this.bitbuf = 0; this.bitcnt = 0; }
  writeBits(value, count) {
    this.bitbuf |= (value & ((1 << count) - 1)) << this.bitcnt;
    this.bitcnt += count;
    while (this.bitcnt >= 8) {
      this.bytes.push(this.bitbuf & 0xff);
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  finish() {
    if (this.bitcnt > 0) { this.bytes.push(this.bitbuf & 0xff); this.bitbuf = 0; this.bitcnt = 0; }
    return new Uint8Array(this.bytes);
  }
}

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;

class Matcher {
  constructor(data, lo, hi) {
    this.d = data;
    this.lo = lo;
    this.head = new Int32Array(HASH_SIZE).fill(-1);
    this.prev = new Int32Array(hi - lo).fill(-1);
    this.maxChain = 32;
    this.mLen = 0;
    this.mDistAt = new Uint32Array(LEN_STEPS.length);
  }
  hashAt(p) {
    const d = this.d;
    // 4-byte hash: fewer collisions than 3 bytes, so chains stay short;
    // every match of length >= 4 shares the first 4 bytes.
    return (Math.imul(((d[p] << 24) | (d[p + 1] << 16) | (d[p + 2] << 8) | d[p + 3]), 2654435761) >>> 17) & HASH_MASK;
  }
  insert(p, h) {
    this.prev[p - this.lo] = this.head[h];
    this.head[h] = p;
  }
  // Longest match at pos (result: mLen, and mDistAt[s] = smallest distance
  // achieving at least LEN_STEPS[s]).
  longest(pos, blockEnd, maxLen, h) {
    const d = this.d;
    const limit = maxLen < blockEnd - pos ? maxLen : blockEnd - pos;
    if (limit < 3) { this.mLen = 0; return; }
    const mDistAt = this.mDistAt;
    for (let s = 0; s < LEN_STEPS.length; s++) mDistAt[s] = 0xffffffff;
    let cand = this.head[h];
    let bestLen = 2;
    let chain = 0;
    while (cand >= 0 && chain < this.maxChain) {
      chain++;
      if (pos - cand > 32768) break;
      const dist = pos - cand;
      // The first few candidates are the closest: always measure them fully.
      if (chain <= 4 || d[cand + bestLen] === d[pos + bestLen]) {
        let len = 0;
        const maxWord = limit - 3;
        while (len < maxWord) {
          if (d[cand + len] !== d[pos + len] || d[cand + len + 1] !== d[pos + len + 1] ||
              d[cand + len + 2] !== d[pos + len + 2] || d[cand + len + 3] !== d[pos + len + 3]) break;
          len += 4;
        }
        while (len < limit && d[cand + len] === d[pos + len]) len++;
        for (let s = 0; s < LEN_STEPS.length && LEN_STEPS[s] <= len; s++) {
          if (dist < mDistAt[s]) mDistAt[s] = dist;
        }
        if (len > bestLen) {
          bestLen = len;
          if (len >= limit) break;
        }
      }
      cand = this.prev[cand - this.lo];
    }
    this.mLen = bestLen >= 3 ? bestLen : 0;
  }
}

function parseBlock(d, start, end, litCost, lenCostBase, distCostByCode) {
  const lo = Math.max(0, start - 32768);
  const matcher = new Matcher(d, lo, end);
  for (let p = lo; p < start; p++) matcher.insert(p, matcher.hashAt(p));
  const len = end - start;
  const cost = new Float64Array(len + 1).fill(Infinity);
  const clen = new Uint16Array(len + 1);
  const cdist = new Uint16Array(len + 1);
  cost[0] = 0;
  for (let pos = 0; pos < len; pos++) {
    const c = cost[pos];
    if (!isFinite(c)) continue;
    const gp = start + pos;
    const h = matcher.hashAt(gp);
    const lc = c + litCost[d[gp]];
    if (lc < cost[pos + 1]) { cost[pos + 1] = lc; clen[pos + 1] = 0; }
    if (pos + 3 <= len) {
      matcher.longest(gp, end, Math.min(258, len - pos), h);
      const mLen = matcher.mLen;
      if (mLen >= 3) {
        const mDistAt = matcher.mDistAt;
        for (let s = 0; s < LEN_STEPS.length; s++) {
          const L = LEN_STEPS[s];
          if (L > mLen) break;
          const dist = mDistAt[s];
          if (dist === 0xffffffff) continue;
          const mc = c + lenCostBase[L] + distCostByCode[distCodeOf(dist)];
          if (mc < cost[pos + L]) { cost[pos + L] = mc; clen[pos + L] = L; cdist[pos + L] = dist; }
        }
      }
    }
    matcher.insert(gp, h);
  }
  const elems = [];
  let pos = len;
  while (pos > 0) {
    const L = clen[pos];
    if (L === 0) { elems.push({ lit: d[start + pos - 1] }); pos--; }
    else { elems.push({ len: L, dist: cdist[pos] }); pos -= L; }
  }
  elems.reverse();
  return elems;
}

function freqsOf(elems) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(30);
  for (const e of elems) {
    if (e.lit !== undefined) litFreq[e.lit]++;
    else {
      litFreq[257 + lenCodeOf(e.len)]++;
      distFreq[distCodeOf(e.dist)]++;
    }
  }
  litFreq[256]++;
  return { litFreq, distFreq };
}

function costsFromLengths(litLen, distLen) {
  // A symbol absent from the parse has length 0, but it is NOT free: if the
  // next parse introduces it, its code will be long (it is rare). Price every
  // unseen symbol at the maximum code length.
  const litCost = new Float64Array(288);
  for (let i = 0; i < 288; i++) litCost[i] = litLen[i] === 0 ? 15 : litLen[i];
  const lenCostBase = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const c = lenCodeOf(l);
    const ll = litLen[257 + c] === 0 ? 15 : litLen[257 + c];
    lenCostBase[l] = ll + LEN_EXTRA[c];
  }
  const distCostByCode = new Float64Array(30);
  for (let c = 0; c < 30; c++) distCostByCode[c] = (distLen[c] === 0 ? 15 : distLen[c]) + DIST_EXTRA[c];
  return { litCost, lenCostBase, distCostByCode };
}

function emitBlock(bw, elems, isLast, litLen, distLen) {
  const litCodes = canonicalCodes(litLen);
  const distCodes = canonicalCodes(distLen);
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const seq = [];
  for (let i = 0; i < hlit; i++) seq.push(litLen[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLen[i]);
  const cl = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); cl.push([18, 7, take - 11]); r -= take; }
      if (r >= 3) { cl.push([17, 3, r - 3]); r = 0; }
      while (r-- > 0) cl.push([0, 0, 0]);
    } else {
      cl.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); cl.push([16, 2, take - 3]); r -= take; }
      while (r-- > 0) cl.push([v, 0, 0]);
    }
    i += run;
  }
  const clFreq = new Float64Array(19);
  for (const [s] of cl) clFreq[s]++;
  const clLen = huffmanLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLen);
  const ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  let hclen = 19;
  while (hclen > 4 && clLen[ORDER[hclen - 1]] === 0) hclen--;
  bw.writeBits(isLast ? 1 : 0, 1);
  bw.writeBits(2, 2);
  bw.writeBits(hlit - 257, 5);
  bw.writeBits(hdist - 1, 5);
  bw.writeBits(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.writeBits(clLen[ORDER[k]], 3);
  for (const [s, eb, ev] of cl) {
    bw.writeBits(revBits(clCodes[s], clLen[s]), clLen[s]);
    if (eb > 0) bw.writeBits(ev, eb);
  }
  for (const e of elems) {
    if (e.lit !== undefined) {
      bw.writeBits(revBits(litCodes[e.lit], litLen[e.lit]), litLen[e.lit]);
    } else {
      const lc = lenCodeOf(e.len);
      bw.writeBits(revBits(litCodes[257 + lc], litLen[257 + lc]), litLen[257 + lc]);
      if (LEN_EXTRA[lc] > 0) bw.writeBits(e.len - LEN_BASE[lc], LEN_EXTRA[lc]);
      const dc = distCodeOf(e.dist);
      bw.writeBits(revBits(distCodes[dc], distLen[dc]), distLen[dc]);
      if (DIST_EXTRA[dc] > 0) bw.writeBits(e.dist - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  bw.writeBits(revBits(litCodes[256], litLen[256]), litLen[256]);
}

// The optimal-parsing zlib stream of `data` (256 KiB blocks, 2 iterations).
function deflateOpt(data) {
  const BLOCK = 262144;
  const bw = new BitWriter();
  const fixed = costsFromLengths(FIXED_LITLEN, new Uint8Array(30).fill(5));
  const n = data.length;
  for (let start = 0; start < n; start += BLOCK) {
    const end = Math.min(n, start + BLOCK);
    const isLast = end === n;
    let costs = fixed;
    let elems = null;
    let litLen = null, distLen = null;
    for (let iter = 0; iter < 2; iter++) {
      elems = parseBlock(data, start, end, costs.litCost, costs.lenCostBase, costs.distCostByCode);
      const { litFreq, distFreq } = freqsOf(elems);
      if (distFreq.every((x) => x === 0)) distFreq[0] = 1;
      litLen = huffmanLengths(litFreq, 15);
      distLen = huffmanLengths(distFreq, 15);
      costs = costsFromLengths(litLen, distLen);
    }
    emitBlock(bw, elems, isLast, litLen, distLen);
  }
  const raw = bw.finish();
  const out = new Uint8Array(2 + raw.length + 4);
  out[0] = 0x78; out[1] = 0xda;
  out.set(raw, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

// ---------------------------------------------------------------- final deflate
const FINAL_SETTINGS = [
  { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
  { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
  { level: 9, memLevel: 9, strategy: constants.Z_RLE },
  { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY },
  { level: 9, memLevel: 9, strategy: constants.Z_HUFFMAN_ONLY },
];

// zlib level 9 in 256 KiB blocks (sync-flush boundaries): each block gets its
// own Huffman table. Async only because the streaming API is; the output is
// a pure function of the input bytes and the fixed chunk size.
function deflateChunked(data) {
  return new Promise((resolve, reject) => {
    const d = createDeflateRaw({ level: 9, memLevel: 9 });
    const parts = [];
    d.on('data', (c) => parts.push(c));
    d.on('end', () => {
      const raw = Buffer.concat(parts);
      const out = new Uint8Array(2 + raw.length + 4);
      out[0] = 0x78; out[1] = 0xda;
      out.set(raw, 2);
      const ad = adler32(data);
      out[out.length - 4] = (ad >>> 24) & 0xff;
      out[out.length - 3] = (ad >>> 16) & 0xff;
      out[out.length - 2] = (ad >>> 8) & 0xff;
      out[out.length - 1] = ad & 0xff;
      resolve(out);
    });
    d.on('error', reject);
    const CHUNK = 262144;
    for (let i = 0; i < data.length; i += CHUNK) {
      d.write(data.subarray(i, Math.min(data.length, i + CHUNK)));
      if (i + CHUNK < data.length) d.flush(constants.Z_SYNC_FLUSH);
    }
    d.end();
  });
}

// ---------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const results = [];
for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  const { width, height, rgba } = image;
  // Screen every form/filter at zlib level 6; keep the winner.
  let best = null;
  let spare = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice, spare !== null && spare.length === size ? spare : undefined);
      spare = null;
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      if (best === null || bytes < best.bytes) {
        if (best !== null) spare = best.data;
        best = { form, choice, data, bytes };
      } else spare = data;
    }
  }
  // Final: zlib level 9 (strategy sweep, single shot) and chunked; keep smallest.
  let idat = null;
  for (const s of FINAL_SETTINGS) {
    const z = deflateSync(best.data, s);
    if (idat === null || z.length < idat.length) idat = z;
  }
  const chunked = await deflateChunked(best.data);
  if (chunked.length < idat.length) idat = chunked;
  results.push({ id, width, height, form: best.form, choice: best.choice, data: best.data, idat });
}

// The optimal-parsing deflate wins measurably on filtered (adaptive-filter)
// images and loses on unfiltered ones; run it on the largest such images
// (at most three, bounded work), and use it only when it is actually smaller.
const dpTargets = results
  .filter((r) => r.choice === 'minsum' || r.choice === 'pairs' || r.choice === 'brute')
  .sort((a, b) => b.idat.length - a.idat.length)
  .slice(0, 3);
for (const t of dpTargets) {
  const opt = deflateOpt(t.data);
  if (opt.length < t.idat.length) t.idat = opt;
}

for (const r of results) {
  mkdirSync(join(O, r.id), { recursive: true });
  writeFileSync(join(O, r.id, 'image.png'), pngOfForm(r.width, r.height, r.form, r.idat));
}
