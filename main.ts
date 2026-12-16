// CommonJS require (not ESM import) so Node loads this .ts file directly
// with no module-type detection/reparse overhead at startup.
const { readFileSync, readdirSync, writeFileSync, mkdirSync } = require("node:fs");

// Fastest Top-10 Word Frequency Sprint.
//
// Strategy: one pass over the raw input buffer, counting words in a custom
// open-addressing hash table keyed by the exact byte slice of each word.
// No string is allocated per word occurrence: the table stores only
// (hash, start offset, length, count), and hash hits are always verified
// by an exact byte comparison, so hash collisions (and words like
// "constructor") can never miscount. Only the final top-10 words are
// materialised as strings for output.
//
// Input alphabet is lowercase a-z plus whitespace (space, tab, LF, CR),
// so any byte > 32 is a word byte and any byte <= 32 is a separator.

const inputDir = process.argv[2] ?? "/input";
const outputDir = process.argv[3] ?? "/output";

let inName: string | undefined;
for (const name of readdirSync(inputDir)) {
  if (name.endsWith(".in")) {
    inName = name;
    break;
  }
}
if (inName === undefined) process.exit(0);
const id = inName.slice(0, -3);

const buf = readFileSync(inputDir + "/" + inName);
const n = buf.length;

// --- hash table (open addressing, linear probing) ---
// Size the table from the input length so hidden-size inputs (~88k
// distinct) never trigger a rehash, while small inputs stay cache-hot
// and the final top-10 scan touches few slots.
let cap = 1024;
while (cap * 8 < n && cap < (1 << 19)) cap <<= 1;
let mask = cap - 1;
let hashes = new Uint32Array(cap);
let starts = new Int32Array(cap);
let lens = new Int32Array(cap);
let counts = new Int32Array(cap);
let used = 0;

function grow(): void {
  const oldHashes = hashes;
  const oldStarts = starts;
  const oldLens = lens;
  const oldCounts = counts;
  cap <<= 1;
  mask = cap - 1;
  hashes = new Uint32Array(cap);
  starts = new Int32Array(cap);
  lens = new Int32Array(cap);
  counts = new Int32Array(cap);
  for (let i = 0; i < oldCounts.length; i++) {
    const c = oldCounts[i];
    if (c === 0) continue;
    const h = oldHashes[i];
    let idx = h & mask;
    while (counts[idx] !== 0) idx = (idx + 1) & mask;
    hashes[idx] = h;
    starts[idx] = oldStarts[i];
    lens[idx] = oldLens[i];
    counts[idx] = c;
  }
}

// --- single counting pass ---
let i = 0;
while (i < n) {
  if (buf[i] <= 32) {
    i++;
    continue;
  }
  const start = i;
  // FNV-1a over the word bytes.
  let h = 2166136261;
  while (i < n && buf[i] > 32) {
    h = Math.imul(h ^ buf[i], 16777619);
    i++;
  }
  const len = i - start;
  // Final mix so the low bits (used for bucketing) are well distributed
  // even for words sharing long prefixes.
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15;
  const hash = h >>> 0;

  let idx = hash & mask;
  for (;;) {
    const c = counts[idx];
    if (c === 0) {
      hashes[idx] = hash;
      starts[idx] = start;
      lens[idx] = len;
      counts[idx] = 1;
      used++;
      if (used * 10 > cap * 7) grow();
      break;
    }
    if (hashes[idx] === hash && lens[idx] === len) {
      // Exact byte comparison: never trust the hash alone.
      const s = starts[idx];
      let k = 0;
      while (k < len && buf[s + k] === buf[start + k]) k++;
      if (k === len) {
        counts[idx] = c + 1;
        break;
      }
    }
    idx = (idx + 1) & mask;
  }
}

// --- bounded top-10 selection: never sort all distinct words ---
// `best` holds at most 10 table indices, kept sorted by count desc then
// word asc. Most entries are rejected by a single count comparison
// against the current 10th place; lexicographic comparison of the raw
// byte slices happens only for entries that can actually place.
function lexCompare(aIdx: number, bIdx: number): number {
  const aStart = starts[aIdx];
  const bStart = starts[bIdx];
  const aLen = lens[aIdx];
  const bLen = lens[bIdx];
  const m = aLen < bLen ? aLen : bLen;
  for (let k = 0; k < m; k++) {
    const d = buf[aStart + k] - buf[bStart + k];
    if (d !== 0) return d;
  }
  return aLen - bLen;
}

const best: number[] = [];
for (let idx = 0; idx < cap; idx++) {
  const c = counts[idx];
  if (c === 0) continue;
  if (best.length === 10) {
    const tenth = best[9];
    const tc = counts[tenth];
    if (c < tc) continue;
    if (c === tc && lexCompare(idx, tenth) >= 0) continue;
  }
  let pos = best.length < 10 ? best.length : 9;
  while (pos > 0) {
    const prev = best[pos - 1];
    const pc = counts[prev];
    if (pc > c) break;
    if (pc === c && lexCompare(prev, idx) < 0) break;
    pos--;
  }
  best.splice(pos, 0, idx);
  if (best.length > 10) best.length = 10;
}

let out = "";
for (let t = 0; t < best.length; t++) {
  const idx = best[t];
  out += buf.toString("ascii", starts[idx], starts[idx] + lens[idx]);
  out += " " + counts[idx] + "\n";
}

try {
  writeFileSync(outputDir + "/" + id + ".out", out);
} catch {
  mkdirSync(outputDir, { recursive: true });
  writeFileSync(outputDir + "/" + id + ".out", out);
}
