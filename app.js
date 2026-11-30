/* CDIP MOP swell field — animated wave-ray visualization.
 *
 * Strands are traced through the peak-direction (Dp) field. In the
 * geometric-optics limit that makes them wave rays, so where strands converge
 * you are looking at refractive focusing, not a rendering artifact.
 *
 * Strand speed is the wave group velocity c_g, solved per cell from the linear
 * dispersion relation using the local peak period and water depth. Strands
 * therefore slow and bunch as they climb the shelf, which is the same shoaling
 * that concentrates energy at the coast.
 *
 * Plain ES2020, no dependencies, no build step.
 */
'use strict';

const G = 9.81;
const DEG = Math.PI / 180;

// Reference group speed (m/s) that maps to unit strand pace on screen —
// roughly a 15 s swell in shelf depths off California.
const CG_REF = 9.0;
// On-screen strand pace, in pixels per second, at unit relative group speed.
const PX_PER_SEC = 105;

// Playback rate in simulated seconds per real second: six hours of sea state
// per second, so the ~5-day gridded window loops in about twenty seconds. Held
// constant across the axis so the hourly and 6-hourly sections of the window
// advance at the same physical rate (see _loop).
const SIM_SEC_PER_SEC = 6 * 3600;

// Directional-coherence window for fading out bimodal fronts (see coherence()).
// A smoothly refracting field scores ~0.999 — neighbors differ by a degree or
// two — so the cut sits high and still leaves genuine refraction fully drawn.
const COH_LO = 0.94, COH_HI = 0.995;
const COH_INV = 1 / (COH_HI - COH_LO);

// ---------------------------------------------------------------- palettes

// Perceptually-ordered ramps sampled to 32 buckets. Strands are batched by
// bucket so a frame costs ~32 canvas strokes instead of ~20k.
const NBUCKET = 32;

function ramp(stops) {
  const out = [];
  for (let i = 0; i < NBUCKET; i++) {
    const t = i / (NBUCKET - 1) * (stops.length - 1);
    const k = Math.min(stops.length - 2, Math.floor(t));
    const f = t - k;
    const a = stops[k], b = stops[k + 1];
    out.push([
      Math.round(a[0] + (b[0] - a[0]) * f),
      Math.round(a[1] + (b[1] - a[1]) * f),
      Math.round(a[2] + (b[2] - a[2]) * f),
    ]);
  }
  return out;
}

const PALETTES = {
  // Cool-to-hot, dark-background safe. Reads as "small swell" to "big swell".
  hs: ramp([[26, 51, 92], [32, 110, 168], [56, 178, 186], [140, 214, 142],
            [242, 214, 96], [240, 148, 60], [222, 74, 62]]),
  // Period: short wind sea (gray-green) through long-period groundswell (violet).
  tp: ramp([[70, 88, 92], [78, 140, 130], [110, 190, 150], [186, 214, 130],
            [232, 178, 128], [214, 124, 168], [156, 96, 200]]),
  // Deliberately NOT circular. Direction is a circular quantity, but what is
  // displayed is a clamped sub-range (see _colorRange) covering the swell
  // window that actually reaches California — so a ramp that returned to its
  // starting color would give two different bearings the same hue for no
  // benefit. Distinct endpoints keep the mapping one-to-one over the range
  // shown, which is what makes the shoreward rotation of refraction readable.
  dp: ramp([[232, 122, 64], [222, 196, 84], [120, 204, 120], [64, 178, 214],
            [110, 132, 226], [166, 110, 214], [212, 96, 168]]),
};

const SCALARS = {
  hs: { label: 'Significant wave height', unit: 'm', short: 'Hs' },
  tp: { label: 'Peak period', unit: 's', short: 'Tp' },
  dp: { label: 'Peak direction', unit: '°', short: 'Dp' },
};

// ---------------------------------------------------------------- geometry

// Web Mercator in y so a 10-degree-tall California is not visibly stretched.
const mercY = (lat) => Math.log(Math.tan(Math.PI / 4 + lat * DEG / 2));
const invMercY = (y) => (2 * Math.atan(Math.exp(y)) - Math.PI / 2) / DEG;

// ---------------------------------------------------------------- payload

/** Fetch a .bin.gz, transparently handling servers that pre-decompress it. */
async function fetchGz(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  let buf = await res.arrayBuffer();
  const h = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (h[0] === 0x1f && h[1] === 0x8b) {
    if (typeof DecompressionStream !== 'function') {
      throw new Error('This browser cannot decompress the data.');
    }
    buf = await new Response(
      new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))
    ).arrayBuffer();
  }
  return buf;
}

/** Decode one domain's .bin.gz into typed arrays plus a scatter index. */
async function loadDomain(meta, onProgress) {
  const res = await fetch(`data/${meta.id}.bin.gz`);
  if (!res.ok) throw new Error(`fetch ${meta.id}: HTTP ${res.status}`);

  let buf = await res.arrayBuffer();
  const head = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  // Some hosts set Content-Encoding: gzip and the browser has already
  // decompressed for us; others hand back the raw file. Sniff the magic
  // number rather than trusting either behavior.
  if (head[0] === 0x1f && head[1] === 0x8b) {
    if (typeof DecompressionStream !== 'function') {
      throw new Error('This browser cannot decompress the data (needs DecompressionStream).');
    }
    const ds = new DecompressionStream('gzip');
    buf = await new Response(new Blob([buf]).stream().pipeThrough(ds)).arrayBuffer();
  }
  if (onProgress) onProgress();

  const { nx, ny } = meta.grid;
  const ncell = nx * ny;
  const nwet = meta.nwet;
  const nt = meta.times.length;

  let o = 0;
  const mask = new Uint8Array(buf, o, ncell); o += ncell;
  const shore = new Uint8Array(buf, o, nwet); o += nwet;
  const edge = new Uint8Array(buf, o, nwet); o += nwet;
  const depthQ = new Uint8Array(buf, o, nwet); o += nwet;

  const expected = o + nt * 3 * nwet;
  if (expected !== buf.byteLength) {
    throw new Error(`${meta.id}: payload is ${buf.byteLength} B, expected ${expected} B`);
  }

  const frames = [];
  for (let t = 0; t < nt; t++) {
    frames.push({
      hs: new Uint8Array(buf, o, nwet),
      tp: new Uint8Array(buf, o + nwet, nwet),
      dp: new Uint8Array(buf, o + 2 * nwet, nwet),
    });
    o += 3 * nwet;
  }

  // cellToWet[c] = index into the packed wet arrays, or -1 on land.
  const cellToWet = new Int32Array(ncell).fill(-1);
  const wetToCell = new Int32Array(nwet);
  for (let c = 0, w = 0; c < ncell; c++) {
    if (mask[c]) { cellToWet[c] = w; wetToCell[w] = c; w++; }
  }

  // Depth in meters, per wet cell — needed for the dispersion solve.
  const { logMin, logMax } = meta.vars.depth;
  const depth = new Float32Array(nwet);
  for (let w = 0; w < nwet; w++) {
    depth[w] = Math.pow(10, logMin + (depthQ[w] / 255) * (logMax - logMin));
  }

  return {
    meta, mask, shore, edge, depth, frames, cellToWet, wetToCell,
    nx, ny, ncell, nwet, nt,
    bbox: {
      lonMin: meta.grid.lon0,
      lonMax: meta.grid.lon0 + nx * meta.grid.dlon,
      latMin: meta.grid.lat0,
      latMax: meta.grid.lat0 + ny * meta.grid.dlat,
    },
    cache: new Map(),   // frame index -> expanded field
  };
}

/**
 * Put the archived past in front of a domain's live window.
 *
 * CDIP keeps six hours of gridded nowcast; anything older exists only in the
 * archive the scheduled build keeps (build_data.py, update_past). The archive
 * has its own mask, because the live payload's mask drifts by a few dozen
 * cells from run to run, so each past frame is re-indexed onto this payload's
 * wet cells here. A cell with no value that hour gets tp = 0, which the field,
 * the readout and the trace all treat as missing.
 *
 * Returns the number of hours added, 0 when the archive holds nothing older
 * than the live window yet.
 */
async function loadPast(dom) {
  const id = dom.meta.id;
  const res = await fetch(`data/past/${id}.json`);
  if (!res.ok) throw new Error(res.status === 404 ? 'no archive yet' : `HTTP ${res.status}`);
  const pm = await res.json();
  const { nx, ny } = dom;
  const v = dom.meta.vars;
  if (pm.nx !== nx || pm.ny !== ny) throw new Error('archive is on another grid');
  if (pm.ranges.hs !== v.hs.max || pm.ranges.tp !== v.tp.max || pm.ranges.dp !== v.dp.max) {
    throw new Error('archive uses another scale');
  }
  const buf = await fetchGz(`data/past/${id}.bin.gz`);
  const ncell = nx * ny;
  const pmask = new Uint8Array(buf, 0, ncell);
  const np = pm.npast;
  if (buf.byteLength !== ncell + pm.times.length * 3 * np) {
    throw new Error(`archive is ${buf.byteLength} B, expected ${ncell + pm.times.length * 3 * np} B`);
  }

  // Live wet index -> archive index, or -1 where the archive has no cell.
  const toPast = new Int32Array(dom.nwet).fill(-1);
  for (let c = 0, k = 0; c < ncell; c++) {
    if (!pmask[c]) continue;
    const w = dom.cellToWet[c];
    if (w >= 0) toPast[w] = k;
    k++;
  }

  const t0 = dom.meta.times[0];
  const frames = [], times = [];
  pm.times.forEach((t, j) => {
    if (t >= t0) return;
    const o = ncell + j * 3 * np;
    const src = [new Uint8Array(buf, o, np), new Uint8Array(buf, o + np, np),
                 new Uint8Array(buf, o + 2 * np, np)];
    const f = { hs: new Uint8Array(dom.nwet), tp: new Uint8Array(dom.nwet), dp: new Uint8Array(dom.nwet) };
    for (let w = 0; w < dom.nwet; w++) {
      const k = toPast[w];
      if (k < 0 || !src[1][k]) continue;       // tp stays 0: no value
      f.hs[w] = src[0][k]; f.tp[w] = src[1][k]; f.dp[w] = src[2][k];
    }
    frames.push(f); times.push(t);
  });
  if (!frames.length) return 0;

  dom.frames = frames.concat(dom.frames);
  dom.meta = { ...dom.meta, times: times.concat(dom.meta.times) };
  dom.nt = dom.frames.length;
  dom.nPast = frames.length;
  dom.cache.clear();
  markGaps(dom);
  return frames.length;
}

/**
 * Intervals with no data behind them.
 *
 * The archive is hourly, so a longer step inside it is a run that CDIP
 * refused or that never happened. Interpolating across one would draw six
 * hours of sea state the model never produced. The forecast's 6-hourly steps
 * are the model's own cadence and are interpolated as before; only steps that
 * start in the archive are checked.
 */
function markGaps(dom) {
  const t = dom.meta.times;
  dom.gap = new Uint8Array(dom.nt);
  for (let i = 0; i < Math.min(dom.nPast || 0, dom.nt - 1); i++) {
    if (t[i + 1] - t[i] > 3600 + 60) dom.gap[i] = 1;
  }
}

// ---------------------------------------------------- dispersion & fields

/** Wavenumber from period and depth: Guo (2002) explicit fit, ~0.75% error. */
function waveNumber(omega, h) {
  const x = omega * Math.sqrt(h / G);
  const beta = 2.4908;
  const kh = x * x * Math.pow(1 - Math.exp(-Math.pow(x, beta)), -1 / beta);
  return kh / h;
}

/** Group velocity from the linear dispersion relation. */
function groupSpeed(period, h) {
  if (!(period > 0) || !(h > 0)) return 0;
  const omega = 2 * Math.PI / period;
  const k = waveNumber(omega, h);
  if (!(k > 0)) return 0;
  const kh = k * h;
  // 2kh/sinh(2kh) -> 1 in shallow water, 0 in deep; guard the overflow.
  const n = kh > 20 ? 0.5 : 0.5 * (1 + (2 * kh) / Math.sinh(2 * kh));
  return (omega / k) * n;
}

// Scratch for the coherence pass. Module-scope and reused: these are only
// needed while building a frame, and allocating two ncell-sized arrays per
// frame would churn ~4 MB a time on the San Diego grid.
let _ex = null, _ey = null;

function scratch(ncell) {
  if (!_ex || _ex.length < ncell) {
    _ex = new Float32Array(ncell);
    _ey = new Float32Array(ncell);
  }
  return [_ex, _ey];
}

/**
 * Directional coherence: how well the peak direction agrees with its neighbors.
 *
 * Dp is a *peak* statistic, so in a bimodal sea it is discontinuous. Where a
 * decaying swell and a rising wind sea carry comparable energy, the spectral
 * peak flips between the two systems from one cell to the next, and Dp jumps
 * tens of degrees across a sharp front. Measured on a real frame, cells either
 * side of such a front differ in Tp by ~6 s against ~0.05 s elsewhere, which is
 * the giveaway that this is two wave systems trading places rather than noise.
 *
 * Traced faithfully, those fronts throw adjacent strands off at wildly
 * different angles and read as glitchy straight streaks. Smoothing Dp would be
 * worse than the disease: the average of two distinct wave systems is a
 * direction in which no wave is traveling. Instead we measure the local
 * agreement and let the renderer fade strands out where the peak is ambiguous
 * — the field goes quiet exactly where a single direction stops being a
 * meaningful description of the sea state.
 *
 * Returns the resultant length of the neighborhood's unit direction vectors:
 * 1 where the field is locally parallel, falling toward 0 as it disagrees.
 * Smooth refraction gradients score near 1, so real physics is untouched.
 */
function coherence(dom, EX, EY, VALID) {
  const { nx, ncell } = dom;
  const COH = new Float32Array(ncell);
  for (let w = 0; w < dom.nwet; w++) {
    const c = dom.wetToCell[w];
    let sx = EX[c], sy = EY[c], n = 1;
    if (c >= nx && VALID[c - nx]) { sx += EX[c - nx]; sy += EY[c - nx]; n++; }
    if (c + nx < ncell && VALID[c + nx]) { sx += EX[c + nx]; sy += EY[c + nx]; n++; }
    if (VALID[c - 1]) { sx += EX[c - 1]; sy += EY[c - 1]; n++; }
    if (VALID[c + 1]) { sx += EX[c + 1]; sy += EY[c + 1]; n++; }
    COH[c] = Math.sqrt(sx * sx + sy * sy) / n;
  }
  return COH;
}

/**
 * Expand one time frame into full-grid float arrays.
 *
 * U,V are the propagation direction scaled by group speed, in grid columns and
 * rows per second — the column step carries the 1/cos(lat) metric correction
 * so strands run true on a Mercator canvas. VALID marks usable cells.
 */
function expandFrame(dom, t) {
  const hit = dom.cache.get(t);
  if (hit) return hit;

  const { nx, ny, ncell } = dom;
  const f = dom.frames[t];
  const U = new Float32Array(ncell);
  const V = new Float32Array(ncell);
  const C = new Float32Array(ncell);
  const VALID = new Uint8Array(ncell);

  const hsMax = dom.meta.vars.hs.max;
  const tpMax = dom.meta.vars.tp.max;
  const dlat = dom.meta.grid.dlat;
  const lat0 = dom.meta.grid.lat0;
  const [EX, EY] = scratch(ncell);

  for (let w = 0; w < dom.nwet; w++) {
    const c = dom.wetToCell[w];
    const row = (c / nx) | 0;
    const lat = lat0 + row * dlat;

    if (!f.tp[w]) continue;                  // archived hour with no value here
    const tp = (f.tp[w] / 255) * tpMax;
    const cg = groupSpeed(tp, dom.depth[w]);

    // Dp is the compass direction waves come FROM; propagation is the reverse.
    const th = (f.dp[w] / 255) * 360 * DEG;
    const east = -Math.sin(th), north = -Math.cos(th);

    // Magnitude is group speed *relative* to a typical California value. Real
    // c_g spans only ~4-12 m/s here, so pacing the animation in absolute m/s
    // would be either invisible or a blur depending on zoom; carrying the
    // ratio instead keeps the physics that matters -- strands visibly slowing
    // and crowding as they shoal -- and lets the view set the overall tempo.
    const rel = cg / CG_REF;
    // The 1/cos(lat) here is the Mercator metric: with it, a column step and a
    // row step cover the same number of screen pixels, so strands run true.
    U[c] = (east * rel) / Math.cos(lat * DEG);
    V[c] = north * rel;
    C[c] = (f.hs[w] / 255) * hsMax;
    VALID[c] = 1;
    EX[c] = east; EY[c] = north;
  }

  const out = { U, V, C, VALID, COH: coherence(dom, EX, EY, VALID) };
  dom.cache.set(t, out);
  // Playback only ever needs the two bracketing frames; keep a little slack.
  if (dom.cache.size > 4) dom.cache.delete(dom.cache.keys().next().value);
  return out;
}

/** Bilinear sample that renormalizes over whichever corners are in water. */
function sampleBilinear(A, VALID, nx, ny, col, row, out) {
  const j0 = Math.floor(col), i0 = Math.floor(row);
  if (j0 < 0 || i0 < 0 || j0 >= nx - 1 || i0 >= ny - 1) return false;
  const fx = col - j0, fy = row - i0;
  let acc = 0, wsum = 0;
  for (let di = 0; di < 2; di++) {
    for (let dj = 0; dj < 2; dj++) {
      const c = (i0 + di) * nx + (j0 + dj);
      if (!VALID[c]) continue;
      const w = (dj ? fx : 1 - fx) * (di ? fy : 1 - fy);
      acc += A[c] * w; wsum += w;
    }
  }
  if (wsum < 0.35) return false;   // mostly land: treat as out of bounds
  out.v = acc / wsum;
  return true;
}

// ------------------------------------------------------------ hindcast

// Playback rates for the hindcast, in simulated seconds per real second. An
// event plays at the live page's rate; a year of daily samples would take
// half an hour at that pace, so it runs at four days a second.
const HIND_RATE = { event: SIM_SEC_PER_SEC, year: 4 * 86400 };

/**
 * Decode one full hindcast file: every listed site, Hs/Tp/Dp as the live grid
 * carries them, plus the sea/swell split. Layout from build_hindcast.py
 * pack_full(): uint8 valid[ns], then per time, per var in meta.vars, uint8[ns].
 * tp == 0 marks a sample the station file has no value for.
 */
function decodeHind(meta, buf) {
  const ns = meta.nsites, nt = meta.times.length, nv = meta.vars.length;
  const need = ns + nt * nv * ns;
  if (buf.byteLength !== need) {
    throw new Error(`${meta.id}: payload ${buf.byteLength} B, expected ${need} B`);
  }
  const frames = [];
  for (let k = 0; k < nt; k++) {
    const f = {};
    meta.vars.forEach((v, j) => { f[v] = new Uint8Array(buf, ns + (k * nv + j) * ns, ns); });
    frames.push(f);
  }
  return {
    meta, frames, ns, nt,
    valid: new Uint8Array(buf, 0, ns),
    phase: Float32Array.from({ length: ns }, () => Math.random()),
    jit: Float32Array.from({ length: ns }, () => 0.7 + Math.random() * 0.6),
  };
}

/** Column of a global site index in a decoded file, or -1. */
function colOf(set, site) {
  const k = site - set.meta.site0;
  if (k < 0 || k % set.meta.siteStride) return -1;
  const c = k / set.meta.siteStride;
  return c < set.ns && set.valid[c] ? c : -1;
}

/** Fractional frame index of an epoch time in a file's axis, clamped. */
function frameAt(set, t) {
  const tt = set.meta.times, n = tt.length;
  if (t <= tt[0]) return 0;
  if (t >= tt[n - 1]) return n - 1;
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (tt[m] <= t) lo = m; else hi = m; }
  return lo + (t - tt[lo]) / (tt[hi] - tt[lo]);
}

// ---------------------------------------------------------------- the app

class SwellView {
  constructor(root) {
    this.root = root;
    this.layers = {
      bathy: root.querySelector('#l-bathy'),
      fur: root.querySelector('#l-fur'),
      coast: root.querySelector('#l-coast'),
      bands: root.querySelector('#l-bands'),
      ui: root.querySelector('#l-ui'),
    };
    this.ctx = {};
    for (const k of Object.keys(this.layers)) {
      this.ctx[k] = this.layers[k].getContext('2d');
    }

    this.domains = {};        // id -> decoded payload
    this.metas = {};
    this.active = null;
    this.scalar = 'hs';
    this.playing = true;
    this.tf = 0;              // fractional frame index
    this.density = 1.0;
    this.particles = null;
    this.pinned = null;       // clicked cell for the time series
    this.hover = null;
    this.loadingDetail = false;
    // Set by pinning a point or by the past button; from then on every grid
    // the view switches to brings its archived past along with it.
    this.wantPast = false;
    // 'live', or 'hind' while a hindcast event or year is shown. In hindcast
    // mode the grids are only the background (bathymetry and coastline): the
    // values come from the alongshore stations, which is all that exists for
    // the past.
    this.mode = 'live';
    this.hind = null;

    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this._bindEvents();
  }

  // --- projection -------------------------------------------------------

  /** Fit a bbox into the canvas, preserving Mercator aspect. */
  setView(bbox, padFrac = 0.02) {
    const w = this.cssW, h = this.cssH;
    const y0 = mercY(bbox.latMin), y1 = mercY(bbox.latMax);
    const lonSpan = bbox.lonMax - bbox.lonMin;
    const ySpan = y1 - y0;
    // Mercator x is in radians of longitude to match y's units.
    const xSpan = lonSpan * DEG;
    const s = Math.min(w / xSpan, h / ySpan) * (1 - padFrac);
    this.view = {
      cx: (bbox.lonMin + bbox.lonMax) / 2 * DEG,
      cy: (y0 + y1) / 2,
      s,
    };
    this._afterViewChange();
  }

  toScreen(lon, lat) {
    const { cx, cy, s } = this.view;
    return [
      this.cssW / 2 + (lon * DEG - cx) * s,
      this.cssH / 2 - (mercY(lat) - cy) * s,
    ];
  }

  toLonLat(px, py) {
    const { cx, cy, s } = this.view;
    return [
      (cx + (px - this.cssW / 2) / s) / DEG,
      invMercY(cy + (this.cssH / 2 - py) / s),
    ];
  }

  /** Screen pixels per grid cell, used to pick the right domain and density. */
  pxPerCell(dom) {
    const d = dom || this.active;
    if (!d) return 1;
    return d.meta.grid.dlon * DEG * this.view.s;
  }

  /**
   * Per-row / per-column screen coordinates for the active grid.
   *
   * Screen x is exactly linear in column, so it needs two numbers. Screen y is
   * not linear in row — that is the whole point of Mercator — but it is smooth,
   * so a per-row table with linear interpolation between entries is exact to
   * well under a pixel. This turns the inverse projection from a transcendental
   * per particle per frame into a table lookup, which is what lets the strand
   * count and the visible-cell scan stay cheap while panning.
   */
  _buildLUT() {
    const d = this.active;
    const { lat0, dlat, lon0, dlon } = d.meta.grid;
    const syRow = new Float32Array(d.ny);
    for (let r = 0; r < d.ny; r++) {
      syRow[r] = this.cssH / 2 - (mercY(lat0 + r * dlat) - this.view.cy) * this.view.s;
    }
    this.lut = {
      syRow,
      x0: this.cssW / 2 + (lon0 * DEG - this.view.cx) * this.view.s,
      dx: dlon * DEG * this.view.s,
    };
  }

  _projX(col) { return this.lut.x0 + col * this.lut.dx; }

  _projY(row) {
    const t = this.lut.syRow;
    if (row <= 0) return t[0] + row * (t[1] - t[0]);
    const n = t.length;
    if (row >= n - 1) return t[n - 1] + (row - n + 1) * (t[n - 1] - t[n - 2]);
    const i = row | 0;
    return t[i] + (row - i) * (t[i + 1] - t[i]);
  }

  /**
   * Wet cells currently on screen, for seeding strands.
   *
   * Seeding from the whole domain and rejecting off-screen candidates looks
   * fine statewide and collapses when zoomed in: almost every draw misses the
   * viewport, particles get parked, and the field goes sparse exactly where the
   * detail matters. Sampling from a precomputed visible set is uniform at every
   * zoom and costs one pass per view change.
   */
  _rebuildVisible() {
    const d = this.active;
    const m = 24;
    const vis = [];
    for (let w = 0; w < d.nwet; w++) {
      const c = d.wetToCell[w];
      const row = (c / d.nx) | 0, col = c - row * d.nx;
      const y = this._projY(row);
      if (y < -m || y > this.cssH + m) continue;
      const x = this._projX(col);
      if (x < -m || x > this.cssW + m) continue;
      vis.push(w);
    }
    this.visible = vis;
  }

  // --- lifecycle --------------------------------------------------------

  async init() {
    const idx = await (await fetch('data/index.json')).json();
    this.index = idx;
    for (const d of idx.domains) this.metas[d.id] = d;

    this._status(`loading statewide field — ${(idx.domains[0].bytes.gz / 1e6).toFixed(2)} MB`);
    const meta = await (await fetch('data/ca.json')).json();
    this.domains.ca = await loadDomain(meta);
    this.active = this.domains.ca;

    this._buildCountyPicker();
    this._buildSourcePicker();
    this.resize();
    this.setView(this.active.bbox);
    this._buildParticles();
    this._status(null);
    this._syncChrome();
    this._loop();
  }

  resize() {
    const box = this.root.querySelector('.stage').getBoundingClientRect();
    this.cssW = Math.max(320, Math.floor(box.width));
    this.cssH = Math.max(320, Math.floor(box.height));
    for (const k of Object.keys(this.layers)) {
      const cv = this.layers[k];
      // The bathymetry wash is written with putImageData, which bypasses the
      // canvas transform — so it lives at CSS resolution and is stretched by
      // the browser. It is a soft background; 1x is indistinguishable.
      const scale = k === 'bathy' ? 1 : this.dpr;
      cv.width = Math.floor(this.cssW * scale);
      cv.height = Math.floor(this.cssH * scale);
      cv.style.width = this.cssW + 'px';
      cv.style.height = this.cssH + 'px';
      this.ctx[k].setTransform(scale, 0, 0, scale, 0, 0);
    }
  }

  _status(msg) {
    const el = this.root.querySelector('#status');
    el.textContent = msg || '';
    el.style.display = msg ? 'block' : 'none';
  }

  // --- particles --------------------------------------------------------

  _targetCount() {
    const area = this.cssW * this.cssH;
    return Math.round(Math.min(34000, area / 32) * this.density);
  }

  _buildParticles() {
    const n = this._targetCount();
    this.particles = {
      col: new Float32Array(n),
      row: new Float32Array(n),
      age: new Float32Array(n),
      life: new Float32Array(n),
      n,
      // Strands actually stepped this frame. The adaptive controller moves
      // this, not the allocation, so quality changes cost no garbage.
      active: n,
    };
    // Scratch for the per-frame counting sort of segments into color buckets.
    // Preallocated because this is the hot path: growing 32 plain arrays by
    // ~100k pushes every frame was the single largest cost in the loop.
    this.seg = {
      xy: new Float32Array(n * 4),
      bucket: new Uint8Array(n),
      sorted: new Float32Array(n * 4),
      count: new Int32Array(NBUCKET),
      offset: new Int32Array(NBUCKET + 1),
    };
    for (let i = 0; i < n; i++) this._respawn(i);
  }

  /** Drop a particle on a random wet cell that is currently on screen. */
  _respawn(i) {
    const d = this.active, p = this.particles;
    const vis = this.visible;
    if (!vis || !vis.length) {
      // Nothing of the model is in view; park it and retry next frame.
      p.col[i] = -1; p.row[i] = -1; p.age[i] = 0; p.life[i] = 1;
      return;
    }
    const w = vis[(Math.random() * vis.length) | 0];
    const c = d.wetToCell[w];
    const row = (c / d.nx) | 0, col = c - row * d.nx;
    p.col[i] = col + Math.random() - 0.5;
    p.row[i] = row + Math.random() - 0.5;
    p.age[i] = 0;
    // Lifetime must outlast the trail, or strands are cut off mid-hair.
    p.life[i] = 65 + Math.random() * 95;
  }

  // --- domain switching -------------------------------------------------

  /** The county grid whose footprint contains a point, if any. */
  _countyAt(lon, lat) {
    let best = null, bestArea = Infinity;
    for (const m of this.index.domains) {
      if (m.id === 'ca') continue;
      const b = m.bbox;
      if (lon <= b.lonMin || lon >= b.lonMax || lat <= b.latMin || lat >= b.latMax) continue;
      // County footprints overlap slightly at their shared edges; prefer the
      // smaller one so a point near a boundary lands in the tighter grid.
      const area = (b.lonMax - b.lonMin) * (b.latMax - b.latMin);
      if (area < bestArea) { bestArea = area; best = m; }
    }
    return best;
  }

  async _maybeSwitchDomain() {
    if (this.mode === 'hind') this._maybeSwitchHind();
    if (this.loadingDetail) return;

    const [lonC, latC] = this.toLonLat(this.cssW / 2, this.cssH / 2);
    const county = this._countyAt(lonC, latC);
    // Switch on the coarse grid's own resolution, not on the view's width in
    // degrees: a wide, short viewport can be very zoomed in and still span a
    // lot of longitude. Once a statewide cell covers more than a couple of
    // screen pixels that grid is visibly blocking, which is exactly where the
    // county grid starts to pay for itself. The two thresholds are hysteresis,
    // so a view sitting near the boundary does not flap between grids.
    const coarsePx = this.pxPerCell(this.domains.ca);
    const onCounty = this.active.meta.id !== 'ca';

    if (county && coarsePx > 2.6 && this.active.meta.id !== county.id) {
      if (!this.domains[county.id]) {
        this.loadingDetail = true;
        this._status(`loading ${county.label} — ${(county.bytes.gz / 1e6).toFixed(2)} MB`);
        try {
          const meta = await (await fetch(`data/${county.id}.json`)).json();
          this.domains[county.id] = await loadDomain(meta);
        } catch (err) {
          this._status(`${county.label} grid failed: ${err.message}`);
          setTimeout(() => this._status(null), 4000);
          this.loadingDetail = false;
          return;
        }
        this._status(null);
        this.loadingDetail = false;
      }
      this._setActive(this.domains[county.id]);
    } else if (onCounty && (!county || coarsePx < 1.7)) {
      this._setActive(this.domains.ca);
    }
  }

  _setActive(dom) {
    if (this.active === dom) return;
    // Keep the same wall-clock instant across the switch; the two grids cover
    // the same window but not necessarily from the same start time.
    const nowT = this._timeAt(this.tf);
    this.active = dom;
    this.tf = this._tfAtTime(nowT);
    if (this.mode === 'hind') {
      this._afterViewChange();
      this._syncChrome();
      return;
    }
    // Order matters: the visible-cell set is rebuilt for the new grid here,
    // and seeding strands depends on it.
    this._afterViewChange();
    this._buildParticles();
    this._syncChrome();
    if (this.wantPast) this._ensurePast();
  }

  /**
   * Load the active grid's archived past, once. The view keeps its instant:
   * frames are prepended, so the fractional index shifts by however many
   * hours arrived.
   */
  async _ensurePast() {
    const d = this.active;
    if (d.pastState) return;
    d.pastState = 'loading';
    this._syncPastButton();
    try {
      const nowT = this._timeAt(this.tf);
      const n = await loadPast(d);
      d.pastState = n ? 'loaded' : 'empty';
      if (this.active === d) {
        this.tf = this._tfAtTime(nowT);
        this._syncChrome();
      }
    } catch (err) {
      d.pastState = 'failed';
      d.pastError = err.message;
    }
    this._syncPastButton();
  }

  _syncPastButton() {
    const b = this.root.querySelector('#past');
    const note = this.root.querySelector('#past-note');
    if (!b) return;
    const d = this.active;
    const st = d.pastState;
    b.classList.toggle('on', st === 'loaded');
    b.textContent = st === 'loading' ? 'loading…' : st === 'loaded' ? 'Loaded' : 'Load';
    if (st === 'loaded') {
      const h = Math.round((d.meta.times[d.nPast] - d.meta.times[0]) / 3600);
      const missing = d.gap ? d.gap.reduce((a, g, i) => a + (g
        ? Math.round((d.meta.times[i + 1] - d.meta.times[i]) / 3600) - 1 : 0), 0) : 0;
      note.textContent = `${h} h before the live window` +
        (missing ? `, ${missing} h of it missing (runs CDIP refused)` : '');
    } else if (st === 'empty') {
      note.textContent = 'the archive holds nothing older than the live window yet';
    } else if (st === 'failed') {
      note.textContent = `could not load: ${d.pastError}`;
    } else {
      note.textContent = 'archived hourly nowcast, up to 48 h back';
    }
  }

  /** True when the current instant falls in an hour the archive does not hold. */
  _inGap() {
    const d = this.active;
    if (!d.gap) return false;
    const i0 = Math.max(0, Math.min(d.nt - 1, Math.floor(this.tf)));
    return !!d.gap[i0] && this.tf - i0 > 1e-6;
  }

  // --- static layers ----------------------------------------------------

  _afterViewChange() {
    if (!this.active) return;
    this._buildLUT();
    this._rebuildVisible();
    this._drawBathy();
    this._drawCoast();
    this._drawBands();
    this._clearFur();
  }

  _clearFur() {
    const c = this.ctx.fur;
    c.clearRect(0, 0, this.cssW, this.cssH);
  }

  /** Subtle depth shading so the shelf and the canyons read under the fur. */
  _drawBathy() {
    const d = this.active, ctx = this.ctx.bathy;
    ctx.clearRect(0, 0, this.cssW, this.cssH);

    // Render at CSS resolution, not device resolution: this is a soft
    // background wash, and at 2x it costs 4x for no visible gain.
    const W = this.cssW, H = this.cssH;
    const img = ctx.createImageData(W, H);
    const px = img.data;
    const { lon0, lat0, dlon, dlat } = d.meta.grid;

    // The inverse projection is separable — x maps to longitude linearly, and
    // only the y axis needs the inverse Mercator. Hoisting it out of the inner
    // loop turns W*H transcendentals into H of them, which is what makes this
    // cheap enough to redraw while panning.
    const cols = new Int32Array(W);
    for (let x = 0; x < W; x++) {
      const lon = (this.view.cx + (x - W / 2) / this.view.s) / DEG;
      cols[x] = Math.round((lon - lon0) / dlon);
    }
    const rows = new Int32Array(H);
    for (let y = 0; y < H; y++) {
      const lat = invMercY(this.view.cy + (H / 2 - y) / this.view.s);
      rows[y] = Math.round((lat - lat0) / dlat);
    }

    for (let y = 0; y < H; y++) {
      const row = rows[y];
      if (row < 0 || row >= d.ny) continue;
      const base = row * d.nx;
      for (let x = 0; x < W; x++) {
        const col = cols[x];
        if (col < 0 || col >= d.nx) continue;
        const w = d.cellToWet[base + col];
        if (w < 0) continue;
        const o = (y * W + x) * 4;
        // log depth 1 m -> 1000 m mapped to a narrow dark blue band
        const t = Math.max(0, Math.min(1, (Math.log10(d.depth[w]) - 0.3) / 2.7));
        const shade = 1 - t;                    // shallow = slightly brighter
        px[o] = 18 + 22 * shade;
        px[o + 1] = 31 + 38 * shade;
        px[o + 2] = 50 + 52 * shade;
        // Alpha must reach zero at the model-domain edge, not merely dim: any
        // floor here redraws the staircase of the domain boundary as a hard
        // line, which reads as geography and is not.
        const e = d.edge[w] / 255;
        px[o + 3] = 172 * e * e;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  _drawCoast() {
    const d = this.active, ctx = this.ctx.coast;
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    const r = Math.max(0.8, Math.min(2.2, this.pxPerCell() * 0.7));

    ctx.fillStyle = 'rgba(214, 228, 240, 0.9)';
    for (let w = 0; w < d.nwet; w++) {
      if (!d.shore[w]) continue;
      const c = d.wetToCell[w];
      const row = (c / d.nx) | 0, col = c - row * d.nx;
      const sy = this._projY(row);
      if (sy < -4 || sy > this.cssH + 4) continue;
      const sx = this._projX(col);
      if (sx < -4 || sx > this.cssW + 4) continue;
      ctx.fillRect(sx - r / 2, sy - r / 2, r, r);
    }
  }

  // --- sea / swell at the coast ----------------------------------------

  /**
   * Load the coastal band split.
   *
   * This cannot come from the grid. The gridded MOP products publish bulk
   * Hs/Tp/Dp/Ta only -- their waveFrequency dimension carries no data variable,
   * so there is no per-frequency energy and no a1/b1 to partition. The
   * alongshore stations do carry spectra, so the split is computed there and
   * drawn as a fringe over the field. The two sources are different products,
   * which is exactly why the fringe is drawn as discrete vectors rather than
   * blended into the fur.
   */
  async _loadBands() {
    if (this.bands) return true;
    this._status('loading coastal sea/swell split…');
    try {
      const meta = await (await fetch('data/live_bands.json')).json();
      const sm = await (await fetch('data/sites.json')).json();
      const sbuf = await fetchGz('data/sites.bin.gz');
      const buf = await fetchGz('data/live_bands.bin.gz');
      const ns = meta.nsites, nt = meta.times.length;
      const need = ns + nt * 4 * ns;
      if (buf.byteLength !== need) {
        throw new Error(`payload ${buf.byteLength} B, expected ${need} B`);
      }
      const n = sm.n;
      const frames = [];
      for (let k = 0; k < nt; k++) {
        const o = ns + k * 4 * ns;
        frames.push({
          hsw: new Uint8Array(buf, o, ns), dsw: new Uint8Array(buf, o + ns, ns),
          hse: new Uint8Array(buf, o + 2 * ns, ns), dse: new Uint8Array(buf, o + 3 * ns, ns),
        });
      }
      this.bands = {
        meta, frames,
        valid: new Uint8Array(buf, 0, ns),
        lat: new Float32Array(sbuf, 0, n),
        lon: new Float32Array(sbuf, 4 * n, n),
        stride: meta.siteStride,
        ns,
      };
      this._status(null);
      return true;
    } catch (err) {
      this._status(`sea/swell split failed: ${err.message}`);
      setTimeout(() => this._status(null), 4000);
      return false;
    }
  }

  /** Nearest band frame to the grid's current instant. */
  _bandFrame() {
    const want = this._timeAt(this.tf);
    const t = this.bands.meta.times;
    let best = 0, bd = Infinity;
    for (let i = 0; i < t.length; i++) {
      const d = Math.abs(t[i] - want);
      if (d < bd) { bd = d; best = i; }
    }
    // The split is 3-hourly. Further than that from any of its frames, the
    // nearest one describes some other time, so draw nothing.
    return bd <= 3 * 3600 ? best : -1;
  }

  _drawBands() {
    const ctx = this.ctx.bands;
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    if (this.mode === 'hind') { if (this.showBands) this._drawHindBands(); return; }
    if (!this.showBands || !this.bands) return;

    const B = this.bands;
    const bf = this._bandFrame();
    if (bf < 0) return;
    const F = B.frames[bf];
    const hm = B.meta.hsMax;
    // Long enough to read against the fur, short enough not to smother it.
    const LEN = 26;

    // Thin by on-screen spacing. The sites are ~430 m apart, so zoomed into one
    // county they would otherwise stack into a solid band and bury the field
    // this overlay is meant to annotate. Target roughly one vector per 11 px.
    const spacingPx = 430 * this.view.s * DEG / 111320;
    const step = Math.max(1, Math.round(11 / Math.max(spacingPx, 0.01)));

    for (const [key, dkey, col] of [['hsw', 'dsw', 'rgba(96,178,232,0.95)'],
                                    ['hse', 'dse', 'rgba(236,168,92,0.95)']]) {
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      for (let c = 0; c < B.ns; c += step) {
        if (!B.valid[c]) continue;
        const site = c * B.stride;
        const [x, y] = this.toScreen(B.lon[site], B.lat[site]);
        if (x < -30 || y < -30 || x > this.cssW + 30 || y > this.cssH + 30) continue;
        const hs = F[key][c] / 255 * hm;
        if (hs < 0.05) continue;
        const th = F[dkey][c] / 255 * 360 * DEG;
        // Compass bearing the energy comes FROM; screen y runs south.
        const L = LEN * Math.sqrt(hs);
        ctx.moveTo(x, y);
        ctx.lineTo(x + Math.sin(th) * L, y - Math.cos(th) * L);
      }
      ctx.stroke();
    }
  }

  // --- animation --------------------------------------------------------

  /**
   * Hold the frame rate by trading strand count for it.
   *
   * The cost per strand varies by an order of magnitude across machines, and
   * the right count is not knowable at build time. Measuring the achieved
   * frame time and steering to it is both more robust than a tuned constant
   * and self-correcting when the user zooms into the denser grid.
   */
  _autoQuality(dt) {
    const p = this.particles;
    this._ema = this._ema ? this._ema * 0.9 + dt * 0.1 : dt;
    if ((this._tick = (this._tick || 0) + 1) < 20) return;
    this._tick = 0;

    const floor = Math.round(p.n * 0.2);
    if (this._ema > 1 / 42 && p.active > floor) {
      p.active = Math.max(floor, Math.round(p.active * 0.9));
    } else if (this._ema < 1 / 57 && p.active < p.n) {
      p.active = Math.min(p.n, Math.round(p.active * 1.06) + 32);
    }
  }

  /** Epoch seconds at a fractional frame index. The axis is non-uniform, so
   *  this is where "frame 7.5" becomes an actual instant. */
  _timeAt(tf) {
    const times = this.active.meta.times;
    const i = Math.max(0, Math.min(times.length - 2, Math.floor(tf)));
    return times[i] + (times[i + 1] - times[i]) * (tf - i);
  }

  /** Fractional frame index at an epoch time, clamped to the window. */
  _tfAtTime(t) {
    const times = this.active.meta.times;
    const n = times.length;
    if (t <= times[0]) return 0;
    if (t >= times[n - 1]) return n - 1;
    let i = 0;
    while (times[i + 1] < t) i++;
    return i + (t - times[i]) / (times[i + 1] - times[i]);
  }

  _loop() {
    const step = (now) => {
      const dt = Math.min(0.05, (now - (this._last || now)) / 1000);
      this._last = now;
      this._autoQuality(dt);

      if (this.mode === 'hind') {
        this._hindStep(dt);
        requestAnimationFrame(step);
        return;
      }
      if (this.playing) {
        // Advance at a constant rate in *simulated* time, not in frames. The
        // gridded axis is not uniform: the nowcast is hourly, then the forecast
        // drops to 6-hourly and runs about four days out. Stepping by frame
        // index would race through the forecast six times faster than the
        // nowcast while the strands claim to move at the group velocity.
        const times = this.active.meta.times;
        const i = Math.max(0, Math.min(times.length - 2, Math.floor(this.tf)));
        const gapSec = Math.max(1, times[i + 1] - times[i]);
        this.tf += dt * SIM_SEC_PER_SEC / gapSec;
        if (this.tf >= this.active.nt - 1) this.tf = 0;
        this._syncTime();
      }
      this._advect(dt);
      if (this.showBands) {
        const bf = this._bandFrame();
        if (bf !== this._lastBandFrame) { this._lastBandFrame = bf; this._drawBands(); }
      }
      this._drawReadout();
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  _advect(dt) {
    const d = this.active, p = this.particles, ctx = this.ctx.fur;

    // Fade the previous strands rather than clearing, which is what turns
    // moving points into fur.
    ctx.globalCompositeOperation = 'destination-out';
    // Strand length is pace x persistence: at ~105 px/s this leaves a tail of
    // roughly 70 px, which is what reads as fur rather than as moving dots.
    ctx.fillStyle = `rgba(0,0,0,${1 - Math.pow(0.974, dt * 60)})`;
    ctx.fillRect(0, 0, this.cssW, this.cssH);
    ctx.globalCompositeOperation = 'source-over';

    // An hour the archive does not hold: the fur fades out rather than being
    // interpolated across hours the model output never reached us for.
    if (this._inGap()) return;

    const i0 = Math.min(d.nt - 1, Math.floor(this.tf));
    const i1 = Math.min(d.nt - 1, i0 + 1);
    const fT = this.tf - i0;
    const A = expandFrame(d, i0), B = expandFrame(d, i1);

    const pal = PALETTES[this.scalar];
    const seg = this.seg;
    seg.count.fill(0);
    let nseg = 0;
    const wantHs = this.scalar === 'hs';

    // Convert the on-screen pace into grid cells, so strands move at the same
    // apparent speed whether the view is the whole state or one beach.
    const stepCells = (dt * PX_PER_SEC) / Math.max(0.02, this.pxPerCell());
    const o = { v: 0 };

    const cRange = this._colorRange();
    const cLo = cRange[0], cSpan = 1 / (cRange[1] - cRange[0]);

    // Hoisted out of the loop: these are property chains on a hot path that
    // runs ~25k times a frame, and leaving them inline costs several ms.
    const nx = d.nx, ny = d.ny, ncell = d.ncell;
    const cellToWet = d.cellToWet, edgeArr = d.edge;
    const hs0 = d.frames[i0].hs, hs1 = d.frames[i1].hs;
    const hsScale = d.meta.vars.hs.max / 255;
    const AU = A.U, AV = A.V, BU = B.U, BV = B.V, AVAL = A.VALID, BVAL = B.VALID;
    const COH = A.COH;
    const segXY = seg.xy, segB = seg.bucket, segC = seg.count;

    for (let i = 0; i < p.active; i++) {
      const col = p.col[i], row = p.row[i];
      if (col < 0) { this._respawn(i); continue; }

      const okU = sampleBilinear(AU, AVAL, nx, ny, col, row, o);
      const uA = o.v;
      if (!okU) { this._respawn(i); continue; }
      sampleBilinear(AV, AVAL, nx, ny, col, row, o); const vA = o.v;
      sampleBilinear(BU, BVAL, nx, ny, col, row, o); const uB = o.v;
      sampleBilinear(BV, BVAL, nx, ny, col, row, o); const vB = o.v;

      // Lerp the vector components, not the angle: no branch cut at 0/360.
      const u = uA + (uB - uA) * fT;
      const v = vA + (vB - vA) * fT;

      const nc = col + u * stepCells;
      const nr = row + v * stepCells;

      const x0 = this._projX(col), y0 = this._projY(row);
      const x1 = this._projX(nc), y1 = this._projY(nr);

      p.col[i] = nc; p.row[i] = nr;
      p.age[i] += dt * 60;
      if (p.age[i] > p.life[i]) { this._respawn(i); continue; }

      if (x1 < -50 || y1 < -50 || x1 > this.cssW + 50 || y1 > this.cssH + 50) continue;

      // Stochastic transparency: dissolve strands at the model-domain edge and
      // at the ends of their life without needing a per-strand alpha, which
      // would break the color batching.
      const cell = ((nr + 0.5) | 0) * nx + ((nc + 0.5) | 0);
      const wIdx = (cell >= 0 && cell < ncell) ? cellToWet[cell] : -1;
      if (wIdx < 0) continue;
      const edgeA = edgeArr[wIdx] / 255;
      const lifeA = Math.min(1, Math.min(p.age[i], p.life[i] - p.age[i]) / 12);
      // Fade out across bimodal fronts, where the spectral peak is flipping
      // between two wave systems and Dp is not a meaningful single direction.
      let cohA = (COH[cell] - COH_LO) * COH_INV;
      cohA = cohA < 0 ? 0 : cohA > 1 ? 1 : cohA;
      if (Math.random() > edgeA * lifeA * cohA) continue;

      // Color is read at the cell, not bilinearly: it only picks one of 32
      // buckets, so interpolating it would cost two more samples per particle
      // to change nothing visible.
      const scalarVal = wantHs
        ? (hs0[wIdx] + (hs1[wIdx] - hs0[wIdx]) * fT) * hsScale
        : this._scalarAt(d, i0, i1, fT, wIdx);
      if (scalarVal === null) continue;

      let t = (scalarVal - cLo) * cSpan;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const b = t === 1 ? NBUCKET - 1 : (t * NBUCKET) | 0;

      const k = nseg * 4;
      segXY[k] = x0; segXY[k + 1] = y0; segXY[k + 2] = x1; segXY[k + 3] = y1;
      segB[nseg] = b;
      segC[b]++;
      nseg++;
    }

    // Counting sort so each color's segments end up contiguous, and the whole
    // frame costs 32 strokes instead of one per strand.
    let acc = 0;
    for (let b = 0; b < NBUCKET; b++) { seg.offset[b] = acc; acc += seg.count[b]; }
    seg.offset[NBUCKET] = acc;
    const cursor = seg.count;   // reused as a write cursor
    for (let b = 0; b < NBUCKET; b++) cursor[b] = seg.offset[b];
    for (let i = 0; i < nseg; i++) {
      const b = seg.bucket[i];
      const dst = cursor[b]++ * 4, src = i * 4;
      seg.sorted[dst] = seg.xy[src];
      seg.sorted[dst + 1] = seg.xy[src + 1];
      seg.sorted[dst + 2] = seg.xy[src + 2];
      seg.sorted[dst + 3] = seg.xy[src + 3];
    }

    ctx.lineWidth = Math.max(0.6, Math.min(1.5, this.pxPerCell() * 0.5));
    ctx.lineCap = 'round';
    const S = seg.sorted;
    for (let b = 0; b < NBUCKET; b++) {
      const lo = seg.offset[b], hi = seg.offset[b + 1];
      if (hi === lo) continue;
      const [r, g, bl] = pal[b];
      ctx.strokeStyle = `rgba(${r},${g},${bl},0.78)`;
      ctx.beginPath();
      for (let k = lo * 4; k < hi * 4; k += 4) {
        ctx.moveTo(S[k], S[k + 1]);
        ctx.lineTo(S[k + 2], S[k + 3]);
      }
      ctx.stroke();
    }
  }

  /** Tp / Dp read straight from the packed frames (Hs is already expanded). */
  _scalarAt(d, i0, i1, fT, wIdx) {
    if (wIdx < 0) return null;
    const key = this.scalar;
    const max = d.meta.vars[key].max;
    const a = (d.frames[i0][key][wIdx] / 255) * max;
    const b = (d.frames[i1][key][wIdx] / 255) * max;
    if (key === 'dp') {
      // Shortest-arc interpolation across the 0/360 seam.
      let diff = ((b - a + 540) % 360) - 180;
      return (a + diff * fT + 360) % 360;
    }
    return a + (b - a) * fT;
  }

  _colorRange() {
    const d = this.active;
    if (this.scalar === 'hs' && this.mode === 'hind') {
      const m = this._hindSet().meta;
      return [Math.max(0, m.hsP2), Math.max(0.4, m.hsP98)];
    }
    if (this.scalar === 'hs') {
      const v = d.meta.vars.hs;
      return [Math.max(0, v.p2 ?? 0), Math.max(0.4, v.p98 ?? v.max)];
    }
    if (this.scalar === 'tp') return [5, 22];
    return [180, 330];
  }

  // --- readout ----------------------------------------------------------

  _cellAt(px, py) {
    const d = this.active;
    const [lon, lat] = this.toLonLat(px, py);
    const { lon0, lat0, dlon, dlat } = d.meta.grid;
    const col = Math.round((lon - lon0) / dlon);
    const row = Math.round((lat - lat0) / dlat);
    if (col < 0 || row < 0 || col >= d.nx || row >= d.ny) return null;
    const w = d.cellToWet[row * d.nx + col];
    if (w < 0) return null;
    return { w, col, row, lon, lat };
  }

  /** Readout values at the current instant, interpolated between the two
   *  bracketing frames — the panel ticks hourly through a forecast that is
   *  only stored 6-hourly. Dp takes the shortest arc across the 0/360 seam. */
  _valuesAt(w) {
    const d = this.active;
    const i0 = Math.max(0, Math.min(d.nt - 1, Math.floor(this.tf)));
    const i1 = Math.min(d.nt - 1, i0 + 1);
    const fT = Math.min(1, Math.max(0, this.tf - i0));
    const f0 = d.frames[i0], f1 = d.frames[i1];
    if (this._inGap() || !f0.tp[w] || (fT > 1e-6 && !f1.tp[w])) {
      return { hs: null, tp: null, dp: null, depth: d.depth[w] };
    }
    const a = (f0.dp[w] / 255) * 360, b = (f1.dp[w] / 255) * 360;
    const arc = ((b - a + 540) % 360) - 180;
    return {
      hs: ((f0.hs[w] + (f1.hs[w] - f0.hs[w]) * fT) / 255) * d.meta.vars.hs.max,
      tp: ((f0.tp[w] + (f1.tp[w] - f0.tp[w]) * fT) / 255) * d.meta.vars.tp.max,
      dp: (a + arc * fT + 360) % 360,
      depth: d.depth[w],
    };
  }

  _drawReadout() {
    if (this.mode === 'hind') { this._drawHindReadout(); return; }
    const ctx = this.ctx.ui;
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    const target = this.pinned || this.hover;
    if (!target) { this._panel(null); return; }

    const d = this.active;
    const { lon0, lat0, dlon, dlat } = d.meta.grid;
    const [sx, sy] = this.toScreen(lon0 + target.col * dlon, lat0 + target.row * dlat);

    ctx.strokeStyle = this.pinned ? 'rgba(88,166,255,0.95)' : 'rgba(230,237,243,0.6)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(sx, sy, this.pinned ? 6 : 4, 0, Math.PI * 2);
    ctx.stroke();

    if (this.pinned) {
      ctx.beginPath();
      ctx.moveTo(sx - 11, sy); ctx.lineTo(sx - 7, sy);
      ctx.moveTo(sx + 7, sy); ctx.lineTo(sx + 11, sy);
      ctx.moveTo(sx, sy - 11); ctx.lineTo(sx, sy - 7);
      ctx.moveTo(sx, sy + 7); ctx.lineTo(sx, sy + 11);
      ctx.stroke();
    }
    this._panel(target);
  }

  _panel(target) {
    const el = this.root.querySelector('#readout');
    if (!target) { el.classList.remove('on'); return; }
    el.classList.add('on');

    const d = this.active;
    const v = this._valuesAt(target.w);
    const ns = target.lat >= 0 ? 'N' : 'S';
    const ew = target.lon >= 0 ? 'E' : 'W';

    el.querySelector('.rd-pos').textContent =
      `${Math.abs(target.lat).toFixed(3)}°${ns}  ${Math.abs(target.lon).toFixed(3)}°${ew}`;
    el.querySelector('.rd-depth').textContent = `${v.depth.toFixed(0)} m depth`;
    const none = v.hs === null;
    el.querySelector('.rd-hs').textContent = none ? '—' : `${v.hs.toFixed(2)} m`;
    el.querySelector('.rd-tp').textContent = none ? '—' : `${v.tp.toFixed(1)} s`;
    el.querySelector('.rd-dp').textContent = none ? '—' : `${v.dp.toFixed(0)}°`;
    el.querySelector('.rd-hint').textContent = none
      ? 'no model output archived for this hour'
      : this.pinned
        ? 'pinned — click again to release'
        : 'click to pin a time series';

    this._sparkline(target.w);
  }

  /** Hs trace across the window at the pinned cell, drawn against true time.
   *  Index spacing would stretch the hourly nowcast to look as long as the
   *  6-hourly forecast; here an hour is an hour anywhere on the axis. */
  _sparkline(w) {
    const cv = this.root.querySelector('#spark');
    const ctx = cv.getContext('2d');
    const d = this.active;
    const W = cv.width = 232 * this.dpr, H = cv.height = 46 * this.dpr;
    cv.style.width = '232px'; cv.style.height = '46px';
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const w0 = 232, h0 = 46;
    ctx.clearRect(0, 0, w0, h0);

    const vals = [];
    for (let t = 0; t < d.nt; t++) {
      vals.push(d.frames[t].tp[w] ? (d.frames[t].hs[w] / 255) * d.meta.vars.hs.max : NaN);
    }
    const real = vals.filter((v) => v === v);
    if (!real.length) return;
    const lo = Math.min(...real), hi = Math.max(...real);
    const span = Math.max(0.12, hi - lo);
    const times = d.meta.times;
    const t0 = times[0], tSpan = Math.max(1, times[d.nt - 1] - t0);
    const X = (t) => 3 + ((t - t0) / tSpan) * (w0 - 6);
    const Y = (v) => h0 - 10 - ((v - lo) / span) * (h0 - 20);

    // Divider at the present, when the window straddles it.
    const nowS = Date.now() / 1000;
    if (nowS > t0 && nowS < times[d.nt - 1]) {
      ctx.strokeStyle = 'rgba(139,148,158,0.45)';
      ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(X(nowS), 4); ctx.lineTo(X(nowS), h0 - 6); ctx.stroke();
      ctx.setLineDash([]);
    }

    // Where the live window starts, when the archived past is in front of it.
    if (d.nPast) {
      const xs = X(times[d.nPast]);
      ctx.strokeStyle = 'rgba(139,148,158,0.25)';
      ctx.beginPath(); ctx.moveTo(xs, 4); ctx.lineTo(xs, h0 - 6); ctx.stroke();
    }

    // The line breaks at an hour with no value and across an archive gap,
    // rather than drawing a straight run through hours nobody has.
    ctx.strokeStyle = '#58a6ff';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    let pen = false;
    vals.forEach((v, i) => {
      if (v !== v) { pen = false; return; }
      if (pen && !(d.gap && d.gap[i - 1])) ctx.lineTo(X(times[i]), Y(v));
      else ctx.moveTo(X(times[i]), Y(v));
      pen = true;
    });
    ctx.stroke();

    const now = this._valuesAt(w);
    if (now.hs !== null) {
      const cx = X(this._timeAt(this.tf)), cy = Y(now.hs);
      ctx.fillStyle = '#e6edf3';
      ctx.beginPath(); ctx.arc(cx, cy, 2.6, 0, Math.PI * 2); ctx.fill();
    }

    ctx.fillStyle = '#8b949e';
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText(`${hi.toFixed(2)}`, 3, 9);
    ctx.fillText(`${lo.toFixed(2)}`, 3, h0 - 1);
  }

  // --- chrome -----------------------------------------------------------

  _syncTime() {
    if (this.mode === 'hind') { this._syncHindTime(); return; }
    const d = this.active;
    // The clock reads the interpolated instant, snapped to the hour. The
    // forecast frames sit six hours apart, but the playback clock should not:
    // the field between them is already being drawn by interpolation, so the
    // clock ticks through every hour it crosses rather than jumping six.
    const tSec = this._timeAt(this.tf);
    const dt = new Date(Math.round(tSec / 3600) * 3.6e6);
    const fmt = new Intl.DateTimeFormat([], {
      month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
      timeZone: 'America/Los_Angeles',
    });
    this.root.querySelector('#clock').textContent = fmt.format(dt) + ' PT';

    // Say whether the data is actually current rather than asserting it. The
    // payload is rebuilt on a schedule, and a page that keeps printing
    // "nowcast" after that schedule has failed is worse than one that admits
    // it does not know: the window is supposed to straddle the present, so if
    // the whole series now lies in the past the build has stopped running.
    const last = d.meta.times[d.nt - 1] * 1000;
    const staleH = (Date.now() - last) / 3.6e6;
    const badge = this.root.querySelector('#kind');
    if (staleH > 0) {
      const age = staleH < 48 ? `${Math.round(staleH)} h` : `${Math.round(staleH / 24)} d`;
      badge.textContent = `stale · ${age}`;
      badge.className = 'badge st';
      badge.title = `The forecast window ends ${age} ago, so the scheduled rebuild `
                  + `has not run. Values shown are a snapshot, not current conditions.`;
    } else if (this._inGap()) {
      badge.textContent = 'no data';
      badge.className = 'badge st';
      badge.title = 'The scheduled build did not archive these hours, usually because '
                  + 'CDIP refused that run. Nothing is drawn rather than interpolated.';
    } else {
      const ahead = tSec * 1000 > Date.now();
      const past = d.nPast && tSec < d.meta.times[d.nPast];
      badge.textContent = ahead ? 'forecast' : past ? 'archived' : 'nowcast';
      badge.className = 'badge ' + (ahead ? 'fc' : 'nc');
      badge.title = past ? 'An earlier nowcast, kept by this site\'s build. CDIP keeps '
                         + 'only the last six hours of the gridded nowcast.' : '';
    }

    const sc = this.root.querySelector('#scrub');
    if (document.activeElement !== sc) {
      sc.value = String((tSec - d.meta.times[0]) / 3600);
    }
  }

  _syncChrome() {
    if (this.mode === 'hind') { this._syncHindChrome(); return; }
    this.root.querySelector('#past-grp').style.display = '';
    this.root.querySelector('#bands-note').textContent =
      'from the alongshore stations — the grids carry no spectra';
    const d = this.active;
    // The scrub runs in hours, not frame indices: on a non-uniform axis equal
    // slider travel should mean equal time, and each step is one clock hour.
    const times = d.meta.times;
    this.root.querySelector('#scrub').max = String((times[d.nt - 1] - times[0]) / 3600);
    // Resolution is read from the grid spacing itself — which already reflects
    // any decimation applied at build time — so adding a county needs no
    // matching change here.
    // Rounded to a readable step rather than the literal spacing: 0.002 deg is
    // 223 m of latitude, but the product is universally called 200 m.
    const raw = d.meta.grid.dlon * 111320;
    const m = raw >= 1000 ? Math.round(raw / 500) * 500 : Math.round(raw / 50) * 50;
    const res = m >= 1000 ? `~${(m / 1000).toFixed(m % 1000 ? 1 : 0)} km` : `~${m} m`;
    this.root.querySelector('#domain').textContent = `${d.meta.label} · ${res}`;
    this._syncTime();
    this._legend();
    this._syncPastButton();
  }

  /** Counties, ordered north to south, from the index alone. */
  _buildCountyPicker() {
    const sel = this.root.querySelector('#county');
    const counties = this.index.domains
      .filter((d) => d.id !== 'ca')
      .sort((a, b) => b.bbox.latMax - a.bbox.latMax);
    sel.innerHTML = '<option value="">Zoom to county…</option>';
    for (const c of counties) {
      const o = document.createElement('option');
      o.value = c.id;
      o.textContent = `${c.label} · ${(c.bytes.gz / 1e6).toFixed(1)} MB`;
      sel.appendChild(o);
    }
  }

  _legend() {
    const cv = this.root.querySelector('#legend');
    const ctx = cv.getContext('2d');
    const W = cv.width = 168 * this.dpr, H = cv.height = 10 * this.dpr;
    cv.style.width = '168px'; cv.style.height = '10px';
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const pal = PALETTES[this.scalar];
    for (let i = 0; i < NBUCKET; i++) {
      const [r, g, b] = pal[i];
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect((i / NBUCKET) * 168, 0, 168 / NBUCKET + 1, 10);
    }
    const [lo, hi] = this._colorRange();
    const u = SCALARS[this.scalar].unit;
    this.root.querySelector('#leg-lo').textContent = `${lo.toFixed(lo < 10 ? 1 : 0)}${u}`;
    this.root.querySelector('#leg-hi').textContent = `${hi.toFixed(hi < 10 ? 1 : 0)}${u}`;
    this.root.querySelector('#leg-name').textContent = SCALARS[this.scalar].label;
  }

  // --- hindcast ---------------------------------------------------------

  /** Events and years that have a full view on disk, from their own index. */
  async _buildSourcePicker() {
    const sel = this.root.querySelector('#source');
    sel.innerHTML = '<option value="live">Live: nowcast and forecast</option>';
    try {
      const res = await fetch('data/history/full/index.json');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.hindIndex = await res.json();
    } catch (err) {
      this.hindIndex = { events: [], years: [] };
    }
    const { events, years } = this.hindIndex;
    if (events.length) {
      const og = document.createElement('optgroup');
      og.label = 'Hindcast events, hourly';
      for (const e of events) {
        const o = document.createElement('option');
        o.value = `event:${e.slug}`;
        o.textContent = e.statewideHs90 != null
          ? `${e.slug} · statewide p90 swell ${e.statewideHs90} m` : e.slug;
        og.appendChild(o);
      }
      sel.appendChild(og);
    }
    if (years.length) {
      const og = document.createElement('optgroup');
      og.label = 'Hindcast years, daily';
      for (const y of [...years].reverse()) {
        const o = document.createElement('option');
        o.value = `year:${y.year}`;
        o.textContent = String(y.year);
        og.appendChild(o);
      }
      sel.appendChild(og);
    }
    sel.disabled = !(events.length || years.length);
  }

  async _sites() {
    if (this.sites) return this.sites;
    const sm = await (await fetch('data/sites.json')).json();
    const sb = await fetchGz('data/sites.bin.gz');
    this.sites = {
      names: sm.names, n: sm.n, spacingKm: sm.medianSpacingKm,
      lat: new Float32Array(sb, 0, sm.n), lon: new Float32Array(sb, 4 * sm.n, sm.n),
    };
    return this.sites;
  }

  async _loadHindFile(entry, id) {
    const dir = entry.kind === 'event'
      ? `data/history/full/events/${entry.slug}` : `data/history/full/years/${entry.year}`;
    const meta = await (await fetch(`${dir}/${id}.json`)).json();
    const buf = await fetchGz(`${dir}/${id}.bin.gz`);
    return decodeHind(meta, buf);
  }

  async _setSource(value) {
    this.pinned = null;
    this.hover = null;
    this._clearFur();
    if (value === 'live') {
      this.mode = 'live';
      this.hind = null;
      if (this.showBands && !this.bands) await this._loadBands();
      this._lastBandFrame = -1;
      this._afterViewChange();
      this._buildParticles();
      this._syncChrome();
      return;
    }
    const [kind, key] = value.split(':');
    const list = kind === 'event' ? this.hindIndex.events : this.hindIndex.years;
    const item = list.find((x) => String(kind === 'event' ? x.slug : x.year) === key);
    const entry = { kind, slug: item.slug, year: item.year, files: item.files };
    // Statewide when it exists. A partial build may hold only some counties,
    // and then the view opens on the first of them instead of failing.
    const base = item.files.ca ? 'ca' : Object.keys(item.files)[0];
    this._status(`loading ${key} — ${(item.files[base].gz / 1e6).toFixed(2)} MB`);
    try {
      await this._sites();
      const set = await this._loadHindFile(entry, base);
      this.hind = { entry, base, sets: { [base]: set }, county: null, loading: false,
                    t: set.meta.times[0] };
      this.mode = 'hind';
    } catch (err) {
      this._status(`could not load ${key}: ${err.message}`);
      setTimeout(() => this._status(null), 4000);
      this.root.querySelector('#source').value = 'live';
      return;
    }
    this._status(null);
    if (this.hind.base !== 'ca') {
      const m = this.index.domains.find((d) => d.id === this.hind.base);
      if (m) this.setView(m.bbox);
    }
    this._afterViewChange();
    this._syncChrome();
    this._maybeSwitchHind();
  }

  /** The file currently drawn: the county's when one is loaded and in view. */
  _hindSet() {
    const H = this.hind;
    return (H.county && H.sets[H.county]) || H.sets[H.base];
  }

  /**
   * Same thresholds as the grid switch: zoomed in past the statewide grid's
   * resolution over a county, fetch that county's every-site file.
   */
  async _maybeSwitchHind() {
    const H = this.hind;
    if (!H || H.loading) return;
    const [lonC, latC] = this.toLonLat(this.cssW / 2, this.cssH / 2);
    const county = this._countyAt(lonC, latC);
    const coarsePx = this.pxPerCell(this.domains.ca);
    if (county && coarsePx > 2.6 && H.entry.files[county.id]) {
      if (H.county === county.id) return;
      if (!H.sets[county.id]) {
        H.loading = true;
        const f = H.entry.files[county.id];
        this._status(`loading ${f.label} — every site, ${(f.gz / 1e6).toFixed(2)} MB`);
        try {
          H.sets[county.id] = await this._loadHindFile(H.entry, county.id);
        } catch (err) {
          this._status(`${f.label} failed: ${err.message}`);
          setTimeout(() => this._status(null), 4000);
          H.loading = false;
          return;
        }
        this._status(null);
        H.loading = false;
        if (this.hind !== H) return;
      }
      H.county = county.id;
      this._syncChrome();
      this._drawBands();
    } else if (H.county && H.base === 'ca' && (!county || coarsePx < 1.7)) {
      H.county = null;
      this._syncChrome();
      this._drawBands();
    }
  }

  /** Values at a column, interpolated in time; null where the file has none. */
  _hindValues(S, c, fi) {
    const i0 = Math.min(S.nt - 1, Math.floor(fi)), i1 = Math.min(S.nt - 1, i0 + 1);
    const f = fi - i0, A = S.frames[i0], B = S.frames[i1];
    if (!A.tp[c] || (f > 1e-6 && !B.tp[c])) return null;
    const hm = S.meta.hsMax, tm = S.meta.tpMax;
    const a = A.dp[c] / 255 * 360, b = B.dp[c] / 255 * 360;
    const arc = ((b - a + 540) % 360) - 180;
    return {
      hs: (A.hs[c] + (B.hs[c] - A.hs[c]) * f) / 255 * hm,
      tp: (A.tp[c] + (B.tp[c] - A.tp[c]) * f) / 255 * tm,
      dp: (a + arc * f + 360) % 360,
    };
  }

  /**
   * Draw the hindcast as strands at every site.
   *
   * There is no field between the sites for the past, so nothing is traced
   * through one: each site emits its own ray along its peak direction, the
   * strand running inshore down it, colored exactly as the live fur is. Ray
   * length goes as sqrt(Hs), so a bigger sea reaches further offshore.
   */
  _hindStep(dt) {
    const H = this.hind, S = this._hindSet(), ctx = this.ctx.fur;
    const times = S.meta.times, rate = HIND_RATE[H.entry.kind];
    if (this.playing) {
      H.t += dt * rate;
      if (H.t >= times[times.length - 1]) H.t = times[0];
      this._syncTime();
    }
    const fi = frameAt(S, H.t);
    const fr = Math.floor(fi);
    if (this.showBands && fr !== this._lastBandFrame) { this._lastBandFrame = fr; this._drawBands(); }

    ctx.globalCompositeOperation = 'destination-out';
    // Slower fade than the history page's ribbon, close to the live fur's,
    // so each moving dash leaves a trail and the coast reads as fur.
    ctx.fillStyle = `rgba(0,0,0,${1 - Math.pow(0.95, dt * 60)})`;
    ctx.fillRect(0, 0, this.cssW, this.cssH);
    ctx.globalCompositeOperation = 'source-over';

    const sites = this.sites, st = S.meta.siteStride, s0 = S.meta.site0;
    // Thin by on-screen spacing so a county at full resolution does not pile
    // into a solid band when zoomed out, and so every site draws when zoomed in.
    const spacingPx = sites.spacingKm * 1000 * st * this.view.s * DEG / 111320;
    const step = Math.max(1, Math.round(2 / Math.max(spacingPx * this.density, 0.01)));
    const LEN = Math.max(22, Math.min(90, 12 * Math.sqrt(Math.max(spacingPx, 0.5)) + 22));
    const [cLo, cHi] = this._colorRange();
    const cSpan = 1 / (cHi - cLo);
    const pal = PALETTES[this.scalar];
    const buckets = this._hindBuckets || (this._hindBuckets = Array.from({ length: NBUCKET }, () => []));
    for (const b of buckets) b.length = 0;

    for (let c = 0; c < S.ns; c += step) {
      if (!S.valid[c]) continue;
      const site = s0 + c * st;
      const [x0, y0] = this.toScreen(sites.lon[site], sites.lat[site]);
      if (x0 < -80 || y0 < -80 || x0 > this.cssW + 80 || y0 > this.cssH + 80) continue;
      const v = this._hindValues(S, c, fi);
      if (!v || v.hs < 0.05) continue;

      S.phase[c] += dt * 0.7 * S.jit[c];
      if (S.phase[c] > 1) S.phase[c] -= 1;
      const th = v.dp * DEG;
      // Dp is where the waves come FROM, so the ray runs seaward along it;
      // screen y points south.
      const L = LEN * Math.sqrt(v.hs) * S.jit[c];
      const ux = Math.sin(th) * L, uy = -Math.cos(th) * L;
      const t1 = 1 - S.phase[c], t2 = Math.max(0, t1 - 0.12);

      const val = this.scalar === 'hs' ? v.hs : this.scalar === 'tp' ? v.tp : v.dp;
      let t = (val - cLo) * cSpan;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      buckets[t === 1 ? NBUCKET - 1 : (t * NBUCKET) | 0].push(
        x0 + ux * t1, y0 + uy * t1, x0 + ux * t2, y0 + uy * t2);
    }

    ctx.lineWidth = 1.2;
    ctx.lineCap = 'round';
    for (let b = 0; b < NBUCKET; b++) {
      const q = buckets[b];
      if (!q.length) continue;
      const [r, g, bl] = pal[b];
      ctx.strokeStyle = `rgba(${r},${g},${bl},0.85)`;
      ctx.beginPath();
      for (let k = 0; k < q.length; k += 4) { ctx.moveTo(q[k], q[k + 1]); ctx.lineTo(q[k + 2], q[k + 3]); }
      ctx.stroke();
    }
    this._drawReadout();
  }

  _drawHindBands() {
    const ctx = this.ctx.bands, S = this._hindSet(), sites = this.sites;
    const F = S.frames[Math.round(frameAt(S, this.hind.t))];
    const hm = S.meta.hsMax, st = S.meta.siteStride, s0 = S.meta.site0;
    const spacingPx = sites.spacingKm * 1000 * st * this.view.s * DEG / 111320;
    const step = Math.max(1, Math.round(11 / Math.max(spacingPx, 0.01)));
    for (const [key, dkey, col] of [['hsw', 'dsw', 'rgba(96,178,232,0.95)'],
                                    ['hse', 'dse', 'rgba(236,168,92,0.95)']]) {
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      for (let c = 0; c < S.ns; c += step) {
        if (!S.valid[c] || !F.tp[c]) continue;
        const site = s0 + c * st;
        const [x, y] = this.toScreen(sites.lon[site], sites.lat[site]);
        if (x < -30 || y < -30 || x > this.cssW + 30 || y > this.cssH + 30) continue;
        const hs = F[key][c] / 255 * hm;
        if (hs < 0.05) continue;
        const th = F[dkey][c] / 255 * 360 * DEG;
        const L = 26 * Math.sqrt(hs);
        ctx.moveTo(x, y);
        ctx.lineTo(x + Math.sin(th) * L, y - Math.cos(th) * L);
      }
      ctx.stroke();
    }
  }

  /** Nearest drawn site to a screen point, within 24 px. */
  _siteAt(px, py) {
    if (!this.hind) return null;
    const S = this._hindSet(), sites = this.sites;
    let best = -1, bd = 24 * 24;
    for (let c = 0; c < S.ns; c++) {
      if (!S.valid[c]) continue;
      const site = S.meta.site0 + c * S.meta.siteStride;
      const [x, y] = this.toScreen(sites.lon[site], sites.lat[site]);
      const d = (x - px) ** 2 + (y - py) ** 2;
      if (d < bd) { bd = d; best = site; }
    }
    return best < 0 ? null : { site: best };
  }

  _drawHindReadout() {
    const ctx = this.ctx.ui;
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    const el = this.root.querySelector('#readout');
    const target = this.pinned || this.hover;
    // The pinned site may be in a file that is not the one on screen, e.g.
    // pinned statewide and then zoomed in; read it from whichever holds it.
    const H = this.hind;
    const set = target && [this._hindSet(), ...Object.values(H.sets)]
      .find((S) => colOf(S, target.site) >= 0);
    if (!target || !set) { el.classList.remove('on'); return; }
    el.classList.add('on');

    const site = target.site, sites = this.sites;
    const [sx, sy] = this.toScreen(sites.lon[site], sites.lat[site]);
    ctx.strokeStyle = this.pinned ? 'rgba(88,166,255,0.95)' : 'rgba(230,237,243,0.6)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(sx, sy, this.pinned ? 6 : 4, 0, Math.PI * 2); ctx.stroke();

    const c = colOf(set, site);
    const v = this._hindValues(set, c, frameAt(set, H.t));
    const lat = sites.lat[site], lon = sites.lon[site];
    el.querySelector('.rd-pos').textContent =
      `${lat.toFixed(3)}°N  ${Math.abs(lon).toFixed(3)}°W`;
    const dep = set.meta.depth[c];
    el.querySelector('.rd-depth').textContent =
      `MOP site ${sites.names[site]}` + (dep != null ? ` · ${dep.toFixed(0)} m depth` : '');
    el.querySelector('.rd-hs').textContent = v ? `${v.hs.toFixed(2)} m` : '—';
    el.querySelector('.rd-tp').textContent = v ? `${v.tp.toFixed(1)} s` : '—';
    el.querySelector('.rd-dp').textContent = v ? `${v.dp.toFixed(0)}°` : '—';
    el.querySelector('.rd-hint').textContent = !v ? 'no value in the station file at this hour'
      : this.pinned ? 'pinned — click again to release' : 'click to pin a time series';
    this._hindSparkline(set, c);
  }

  _hindSparkline(S, c) {
    const cv = this.root.querySelector('#spark');
    const ctx = cv.getContext('2d');
    cv.width = 232 * this.dpr; cv.height = 46 * this.dpr;
    cv.style.width = '232px'; cv.style.height = '46px';
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const w0 = 232, h0 = 46;
    ctx.clearRect(0, 0, w0, h0);
    const hm = S.meta.hsMax, times = S.meta.times;
    const vals = S.frames.map((f) => (f.tp[c] ? f.hs[c] / 255 * hm : NaN));
    const real = vals.filter((v) => v === v);
    if (!real.length) return;
    const lo = Math.min(...real), hi = Math.max(...real), span = Math.max(0.12, hi - lo);
    const t0 = times[0], tSpan = Math.max(1, times[times.length - 1] - t0);
    const X = (t) => 3 + ((t - t0) / tSpan) * (w0 - 6);
    const Y = (v) => h0 - 10 - ((v - lo) / span) * (h0 - 20);
    ctx.strokeStyle = '#58a6ff';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    let pen = false;
    vals.forEach((v, i) => {
      if (v !== v) { pen = false; return; }
      if (pen) ctx.lineTo(X(times[i]), Y(v)); else ctx.moveTo(X(times[i]), Y(v));
      pen = true;
    });
    ctx.stroke();
    const v = this._hindValues(S, c, frameAt(S, this.hind.t));
    if (v) {
      ctx.fillStyle = '#e6edf3';
      ctx.beginPath(); ctx.arc(X(this.hind.t), Y(v.hs), 2.6, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = '#8b949e';
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText(`${hi.toFixed(2)}`, 3, 9);
    ctx.fillText(`${lo.toFixed(2)}`, 3, h0 - 1);
  }

  _syncHindTime() {
    const H = this.hind, S = this._hindSet();
    const daily = H.entry.kind === 'year';
    const t = daily ? H.t : Math.round(H.t / 3600) * 3600;
    this.root.querySelector('#clock').textContent = new Intl.DateTimeFormat([], {
      year: 'numeric', month: 'short', day: 'numeric',
      ...(daily ? {} : { hour: '2-digit', minute: '2-digit' }),
      timeZone: daily ? 'UTC' : 'America/Los_Angeles',
    }).format(new Date(t * 1000)) + (daily ? '' : ' PT');
    const badge = this.root.querySelector('#kind');
    badge.textContent = daily ? 'hindcast · daily' : 'hindcast';
    badge.className = 'badge hc';
    badge.title = daily
      ? 'One sample a day, at 00:00 UTC: a snapshot, not a daily mean or maximum.'
      : 'MOP alongshore hindcast, hourly, at the coastal stations only.';
    const sc = this.root.querySelector('#scrub');
    if (document.activeElement !== sc) sc.value = String((H.t - S.meta.times[0]) / 3600);
  }

  _syncHindChrome() {
    const S = this._hindSet(), m = S.meta;
    const times = m.times;
    this.root.querySelector('#scrub').max = String((times[times.length - 1] - times[0]) / 3600);
    const every = m.siteStride === 1 ? 'every site' : `every ${m.siteStride}th site`;
    const km = this.sites.spacingKm * m.siteStride;
    this.root.querySelector('#domain').textContent =
      `${m.label} · ${every}, ~${km < 1 ? Math.round(km * 1000) + ' m' : km.toFixed(1) + ' km'}`;
    this.root.querySelector('#past-grp').style.display = 'none';
    this.root.querySelector('#bands-note').textContent =
      'the same stations, split at 0.0813 Hz and 0.09 Hz';
    this._syncHindTime();
    this._legend();
  }

  // --- input ------------------------------------------------------------

  _bindEvents() {
    const stage = this.root.querySelector('.stage');

    let dragging = false, lastX = 0, lastY = 0, moved = 0;

    stage.addEventListener('pointerdown', (e) => {
      dragging = true; moved = 0;
      lastX = e.clientX; lastY = e.clientY;
      stage.setPointerCapture(e.pointerId);
    });

    stage.addEventListener('pointermove', (e) => {
      const r = stage.getBoundingClientRect();
      const px = e.clientX - r.left, py = e.clientY - r.top;

      if (dragging) {
        const dx = e.clientX - lastX, dy = e.clientY - lastY;
        moved += Math.abs(dx) + Math.abs(dy);
        this.view.cx -= dx / this.view.s;
        this.view.cy += dy / this.view.s;
        lastX = e.clientX; lastY = e.clientY;
        this._afterViewChange();
        this._maybeSwitchDomain();
      } else {
        this.hover = this.mode === 'hind' ? this._siteAt(px, py) : this._cellAt(px, py);
      }
    });

    stage.addEventListener('pointerup', (e) => {
      dragging = false;
      stage.releasePointerCapture(e.pointerId);
      if (moved < 5) {
        const r = stage.getBoundingClientRect();
        if (this.mode === 'hind') {
          const hit = this._siteAt(e.clientX - r.left, e.clientY - r.top);
          this.pinned = (this.pinned && hit && this.pinned.site === hit.site) ? null : hit;
          return;
        }
        const hit = this._cellAt(e.clientX - r.left, e.clientY - r.top);
        this.pinned = (this.pinned && hit && this.pinned.w === hit.w) ? null : hit;
        if (this.pinned && !this.wantPast) { this.wantPast = true; this._ensurePast(); }
      }
    });

    stage.addEventListener('pointerleave', () => { this.hover = null; });

    stage.addEventListener('wheel', (e) => {
      e.preventDefault();
      const r = stage.getBoundingClientRect();
      const px = e.clientX - r.left, py = e.clientY - r.top;
      const [lon, lat] = this.toLonLat(px, py);
      const k = Math.exp(-e.deltaY * 0.0016);
      this.view.s = Math.max(20, Math.min(4.2e6, this.view.s * k));
      // Keep the point under the cursor fixed while zooming.
      this.view.cx = lon * DEG - (px - this.cssW / 2) / this.view.s;
      this.view.cy = mercY(lat) - (this.cssH / 2 - py) / this.view.s;
      this._afterViewChange();
      this._maybeSwitchDomain();
    }, { passive: false });

    this.root.querySelector('#play').addEventListener('click', (e) => {
      this.playing = !this.playing;
      e.currentTarget.textContent = this.playing ? 'Pause' : 'Play';
    });

    this.root.querySelector('#scrub').addEventListener('input', (e) => {
      if (this.mode === 'hind') {
        this.hind.t = this._hindSet().meta.times[0] + parseFloat(e.target.value) * 3600;
        this._syncTime();
        return;
      }
      const t0 = this.active.meta.times[0];
      this.tf = this._tfAtTime(t0 + parseFloat(e.target.value) * 3600);
      this._syncTime();
    });

    this.root.querySelectorAll('[data-scalar]').forEach((b) => {
      b.addEventListener('click', () => {
        this.scalar = b.dataset.scalar;
        this.root.querySelectorAll('[data-scalar]').forEach(
          (o) => o.classList.toggle('on', o === b));
        this._legend();
        this._clearFur();
      });
    });

    this.root.querySelector('#bands').addEventListener('click', async (e) => {
      const b = e.currentTarget;
      if (!this.showBands && this.mode !== 'hind') {
        b.textContent = 'loading…';
        if (!(await this._loadBands())) { b.textContent = 'Off'; return; }
      }
      this.showBands = !this.showBands;
      b.textContent = this.showBands ? 'On' : 'Off';
      b.classList.toggle('on', this.showBands);
      this._lastBandFrame = -1;
      this._drawBands();
    });

    this.root.querySelector('#source').addEventListener('change', (e) => {
      this._setSource(e.target.value);
    });

    this.root.querySelector('#past').addEventListener('click', () => {
      this.wantPast = true;
      this._ensurePast();
    });

    this.root.querySelector('#density').addEventListener('input', (e) => {
      this.density = parseFloat(e.target.value);
      this._buildParticles();
    });

    this.root.querySelector('#reset').addEventListener('click', () => {
      this._setActive(this.domains.ca);
      this.setView(this.domains.ca.bbox);
      this.pinned = null;
      if (this.mode === 'hind') { this.hind.county = null; this._syncChrome(); }
    });

    this.root.querySelector('#county').addEventListener('change', async (e) => {
      const m = this.index.domains.find((d) => d.id === e.target.value);
      if (!m) return;
      const b = m.bbox;
      // Pad the county box so the zoom lands inside the switch threshold and
      // the fur is not pressed against the frame.
      const padLon = (b.lonMax - b.lonMin) * 0.04, padLat = (b.latMax - b.latMin) * 0.04;
      this.setView({
        lonMin: b.lonMin - padLon, lonMax: b.lonMax + padLon,
        latMin: b.latMin - padLat, latMax: b.latMax + padLat,
      });
      await this._maybeSwitchDomain();
    });


    let rt;
    window.addEventListener('resize', () => {
      clearTimeout(rt);
      rt = setTimeout(() => {
        this.resize();
        this._buildParticles();
        this._afterViewChange();
      }, 160);
    });
  }
}

// ---------------------------------------------------------------- bootstrap

window.addEventListener('DOMContentLoaded', () => {
  const app = new SwellView(document.querySelector('#app'));
  window.swell = app;   // handy for poking at the field from the console
  app.init().catch((err) => {
    console.error(err);
    const el = document.querySelector('#status');
    el.style.display = 'block';
    el.textContent = `Could not start: ${err.message}`;
  });
});
