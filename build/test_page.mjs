// Closure tests for the page's decoders, run against the real app.js.
//
// The archive and the hindcast files are re-indexed in the browser: the past
// archive onto the live payload's wet cells, which differ from the archive's
// own mask, and the hindcast onto global site numbers. An off-by-one in either
// still renders as a plausible coastline, so the expected values here are
// worked out by hand from tiny inputs rather than read back from the code.
//
//     node build/test_page.mjs
//
// No browser and no network: app.js is evaluated in a bare context with fetch
// stubbed to serve the in-memory payloads below, uncompressed, which fetchGz
// accepts (it only gunzips when it sees the gzip magic number).

import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const src = fs.readFileSync(path.join(here, '..', process.env.APP_JS || 'app.js'), 'utf8');

function load(files) {
  const fetch = async (url) => {
    if (!(url in files)) return { ok: false, status: 404 };
    const v = files[url];
    return {
      ok: true, status: 200,
      json: async () => v,
      arrayBuffer: async () => v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength),
    };
  };
  const ctx = vm.createContext({ fetch, console, Math, window: { addEventListener() {} } });
  vm.runInContext(src, ctx);
  return ctx;
}

// ---------------------------------------------------------------- archive

// A 3x4 grid. Live wet cells (row-major): 1 2 5 6 9 10  -> wet index 0..5.
// The archive's mask is shifted one column right: 2 3 6 7 10 11.
// So live wet cells 1, 5, 9 (wet 0, 2, 4) have no archive cell at all, and
// live cells 2, 6, 10 (wet 1, 3, 5) are archive cells 0, 2, 4.
const NX = 4, NY = 3;
const liveMask = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0];
const pastMask = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1];
const H = 3600, T0 = 1_757_000_400 - (1_757_000_400 % H);

function liveDomain() {
  const ncell = NX * NY;
  const cellToWet = new Int32Array(ncell).fill(-1);
  let w = 0;
  liveMask.forEach((m, c) => { if (m) cellToWet[c] = w++; });
  const nwet = w;
  const frame = () => ({ hs: new Uint8Array(nwet).fill(200), tp: new Uint8Array(nwet).fill(120),
                         dp: new Uint8Array(nwet).fill(180) });
  return {
    meta: { id: 'tt', times: [T0, T0 + H, T0 + 7 * H],
            vars: { hs: { max: 8 }, tp: { max: 25.5 }, dp: { max: 360 } } },
    nx: NX, ny: NY, nwet, cellToWet, frames: [frame(), frame(), frame()], nt: 3, cache: new Map(),
  };
}

// Archive hours: -5, -4, -1, 0 (the last is inside the live window and must
// not be prepended). -3 and -2 are missing: a refused run.
// Value at archive cell k, hour h: hs = 10*(h+10) + k, so every byte names its
// own hour and cell. Cell 2 has no value at hour -4 (tp = 0).
function archive() {
  const hours = [-5, -4, -1, 0];
  const np = pastMask.reduce((a, b) => a + b, 0);
  const body = [];
  for (const h of hours) {
    const hs = [], tp = [], dp = [];
    for (let k = 0; k < np; k++) {
      const dry = h === -4 && k === 2;
      hs.push(dry ? 0 : 10 * (h + 10) + k);
      tp.push(dry ? 0 : 100 + k);
      dp.push(dry ? 0 : 50 + k);
    }
    body.push(...hs, ...tp, ...dp);
  }
  return {
    json: { nx: NX, ny: NY, npast: np, ranges: { hs: 8, tp: 25.5, dp: 360 },
            times: hours.map((h) => T0 + h * H) },
    bin: Uint8Array.from([...pastMask, ...body]),
  };
}

const tests = [];
const test = (name, fn) => tests.push([name, fn]);

test('past frames land on the right live cells', async () => {
  const a = archive();
  const app = load({ 'data/past/tt.json': a.json, 'data/past/tt.bin.gz': a.bin });
  const d = liveDomain();
  const n = await app.loadPast(d);
  if (n !== 3) throw new Error(`prepended ${n} frames, want 3 (hour 0 is live)`);
  const want = [T0 - 5 * H, T0 - 4 * H, T0 - H, T0, T0 + H, T0 + 7 * H];
  if (String(d.meta.times) !== String(want)) throw new Error(`times ${d.meta.times}`);
  // Hour -1 (frame 2): wet 1 -> archive 0, wet 3 -> archive 2, wet 5 -> archive 4.
  const f = d.frames[2];
  const got = [...f.hs].join(','), exp = [0, 90, 0, 92, 0, 94].join(',');
  if (got !== exp) throw new Error(`hour -1 hs ${got}, want ${exp}`);
  const gotTp = [...f.tp].join(','), expTp = [0, 100, 0, 102, 0, 104].join(',');
  if (gotTp !== expTp) throw new Error(`hour -1 tp ${gotTp}, want ${expTp}`);
  return '6/6 cells at hour -1, including 3 with no archive cell';
});

test('a cell dry in one archived hour reads as missing', async () => {
  const a = archive();
  const app = load({ 'data/past/tt.json': a.json, 'data/past/tt.bin.gz': a.bin });
  const d = liveDomain();
  await app.loadPast(d);
  // Hour -4 is frame 1; archive cell 2 is live wet 3.
  if (d.frames[1].tp[3] !== 0) throw new Error(`tp ${d.frames[1].tp[3]}, want 0`);
  if (d.frames[1].tp[1] !== 100) throw new Error(`neighbor tp ${d.frames[1].tp[1]}, want 100`);
  return 'dry cell 0, neighbor intact';
});

test('the refused run is a gap, the live forecast step is not', async () => {
  const a = archive();
  const app = load({ 'data/past/tt.json': a.json, 'data/past/tt.bin.gz': a.bin });
  const d = liveDomain();
  await app.loadPast(d);
  // Intervals: -5>-4 (1 h), -4>-1 (3 h: gap), -1>0 (1 h), 0>1, 1>7 (forecast).
  const got = [...d.gap].join(','), exp = [0, 1, 0, 0, 0, 0].join(',');
  if (got !== exp) throw new Error(`gap flags ${got}, want ${exp}`);
  return 'one gap, at -4 to -1 h; the 6-hourly forecast step left alone';
});

test('an archive on another grid is refused', async () => {
  const a = archive();
  a.json.nx = 5;
  const app = load({ 'data/past/tt.json': a.json, 'data/past/tt.bin.gz': a.bin });
  const d = liveDomain();
  try { await app.loadPast(d); } catch (e) { return `refused: ${e.message}`; }
  throw new Error('loaded an archive from another grid');
});

// ---------------------------------------------------------------- hindcast

// 3 sites, 2 times, 7 vars. Byte at (t, var j, site c) = 100*t + 10*j + c.
test('hindcast bytes land on the right site, var and hour', async () => {
  const vars = ['hs', 'tp', 'dp', 'hsw', 'dsw', 'hse', 'dse'];
  const ns = 3, nt = 2;
  const bytes = [1, 1, 0];
  for (let t = 0; t < nt; t++) for (let j = 0; j < vars.length; j++) for (let c = 0; c < ns; c++) {
    bytes.push(100 * t + 10 * j + c);
  }
  const app = load({});
  const S = app.decodeHind({ id: 'x', nsites: ns, times: [0, H], vars, site0: 40, siteStride: 4 },
                           Uint8Array.from(bytes).buffer);
  const checks = [
    [S.frames[0].hs[0], 0], [S.frames[0].tp[2], 12], [S.frames[1].dse[1], 161],
    [S.frames[1].hsw[2], 132], [S.valid[2], 0],
  ];
  const bad = checks.filter(([g, w]) => g !== w);
  if (bad.length) throw new Error(`mismatches ${JSON.stringify(bad)}`);
  // Global site 48 is column 2, but column 2 is not valid; 44 is column 1.
  const cols = [app.colOf(S, 44), app.colOf(S, 48), app.colOf(S, 45), app.colOf(S, 36)];
  if (String(cols) !== '1,-1,-1,-1') throw new Error(`colOf ${cols}`);
  return `${checks.length}/${checks.length} bytes, 4/4 site lookups`;
});

test('frameAt finds the fractional index on an uneven axis', async () => {
  const app = load({});
  const S = { meta: { times: [0, 10, 40, 100] } };
  const cases = [[-5, 0], [0, 0], [5, 0.5], [25, 1.5], [70, 2.5], [100, 3], [130, 3]];
  const bad = cases.filter(([t, w]) => Math.abs(app.frameAt(S, t) - w) > 1e-9);
  if (bad.length) throw new Error(`wrong at t=${bad.map((b) => b[0])}`);
  return `${cases.length}/${cases.length} times`;
});

let failed = 0;
for (const [name, fn] of tests) {
  try {
    console.log(`ok    ${name}  (${await fn()})`);
  } catch (e) {
    failed++;
    console.log(`FAIL  ${name}: ${e.message}`);
  }
}
console.log(`\n${tests.length - failed}/${tests.length} passed`);
process.exit(failed ? 1 : 0);
