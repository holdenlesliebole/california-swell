#!/usr/bin/env python3
"""Bake CDIP MOP gridded nowcast+forecast into compact payloads for the browser.

CDIP's THREDDS server sends no Access-Control-Allow-Origin header, so the page
cannot read OPeNDAP directly. This script runs server-side (locally, or in a
scheduled GitHub Action) and commits a quantized binary the page can fetch.

Source: https://thredds.cdip.ucsd.edu/thredds/catalog/cdip/model/MOP_grids/
  CA_0.01_{nowcast,forecast}.nc   statewide, 1000x800 @ 0.01 deg (~1 km)
  D_0.001_{nowcast,forecast}.nc   San Diego, 900x500 @ 0.001 deg (~100 m)

Each carries waveHs, waveTp, waveDp on a lat/lon grid. Nowcast is the trailing
~6 hours at hourly steps; the forecast steps every 6 hours to roughly four
days ahead. The merged axis is therefore non-uniform, and is shipped that way
-- the page interpolates its presentation to hourly rather than baking ~5x
more frames into every payload.

Output per domain, in ../data/:
  <id>.json      grid geometry, time axis, quantization ranges
  <id>.bin.gz    mask + land + depth + quantized frames (layout below)

Binary layout (after gunzip), all little-endian:
  uint8  mask[ny*nx]        1 = wet model cell, 0 = not
  uint8  shore[nwet]        1 = mask boundary in shallow water, i.e. coastline
  uint8  edge[nwet]         0..255 distance ramp from the model-domain edge
  uint8  depth[nwet]        quantized log10 depth, see meta.vars.depth
  then for each time t, in order:
    uint8 hs[nwet], uint8 tp[nwet], uint8 dp[nwet]

Wet cells are stored in row-major order of the mask; the page rebuilds the
scatter index once at load.

Past archive, in ../data/past/ (see update_past):
  <id>.json      grid shape, times, quantization ranges
  <id>.bin.gz    uint8 mask[ny*nx], the archive's own mask, then for each
                 time: uint8 hs[npast], tp[npast], dp[npast]
                 over that mask; tp == 0 marks a cell with no value that hour
CDIP keeps only six hours of gridded nowcast, so the last PAST_H hours exist
nowhere upstream. Each run adds its own nowcast hours to the archive it finds on
disk (restored from the Actions cache) and drops what has aged out.

Exit codes: 0 if anything was rebuilt, 3 if CDIP refused every domain while the
payloads already on disk are still inside STALE_BUDGET_H, 1 otherwise.
"""

from __future__ import annotations

import argparse
import calendar
import gzip
import json
import pathlib
import random
import sys
import time

import netCDF4 as nc
import numpy as np

THREDDS = "https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/model/MOP_grids"

# Quantization ranges. Hs and Tp are clipped, so these need headroom over any
# plausible California sea state. Hs was 8 m until 2026-11-30, but the MOP
# hindcast reaches 17.00 m at SN036 (San Mateo) at 14:00 UTC on 2023-01-05,
# read directly from CDIP on 2026-12-01, so a big northern swell would have
# drawn as a flat 8 m. 20 m clears that 26-year peak at the cost of coarser
# steps; build() logs any samples still clipped. 25.5 s covers the longest
# forerunners.
HS_MAX = 20.0    # m,  -> 7.8 cm per level
TP_MAX = 25.5    # s,  -> 0.1 s per level
DP_MAX = 360.0   # deg, -> 1.41 deg per level
DEPTH_LOG_MIN, DEPTH_LOG_MAX = 0.0, 3.7  # log10 m, 1 m to ~5000 m

# Seconds to wait after CDIP's abuse filter denies a request, one entry per
# retry. Deliberately much longer than the plain-error retry -- the blocks seen
# so far clear on a scale of minutes to hours, not seconds -- and deliberately
# short: waiting out a block that lasts hours is not this job's business, and
# the four-minute budget here has to be paid per domain.
DENIAL_BACKOFF = (60.0, 180.0)

# Consecutive denied domains before the run stops asking. A block is a property
# of the source address, not of the dataset, so once two domains in a row are
# refused the remaining fourteen will be too; trying them anyway costs the job
# an hour it does not have and adds fourteen domains' worth of requests to
# whatever made CDIP object in the first place.
DENIAL_GIVE_UP_AFTER = 2

# Wait before one more pass over every domain, once a whole sweep has been
# refused. The blocks are short enough that the next scheduled run six hours
# later usually gets through, so a second pass a quarter hour later often lands
# the refresh on time instead of leaving the payloads to age a full cycle. One
# extra pass only: waiting out a block that lasts hours is not this job's work.
REFUSAL_RETRY_WAIT = 900.0

# Seconds between domains. A sweep pulls roughly 1.1 GB of float32 over DAP,
# 259 MB of it for Santa Barbara alone, and back to back that sustains about
# 3 MB/s from one address four times a day. Pacing halves the average rate.
# Whether CDIP's filter keys on rate is a guess; the volume is measured, and a
# run six minutes slower costs nothing.
DOMAIN_PACE_S = 25.0

# A refusal of every domain is tolerated while the payloads on disk are younger
# than this. Each payload carries about four days of forecast, so one missed
# refresh is invisible to a visitor: the page keeps showing model values for
# the present hour, from an older cycle. What deserves an alarm is a block that
# persists. Three missed refreshes at the six-hourly cadence.
STALE_BUDGET_H = 18.0

# Hours of gridded nowcast kept behind the live window. CDIP's gridded nowcast
# file holds six hourly steps (checked 2026-11-25: D_0.001_nowcast.nc has
# waveTime = 6), so anything older than that has to be kept here or it is gone.
# Hourly, because that is the nowcast's own cadence; a run CDIP refused leaves
# its six hours missing, and the page shows them as missing rather than
# interpolating across them.
PAST_H = 48.0

# The archive-only pass (--past-only, run hourly) asks CDIP nothing for a domain
# whose newest archived hour is younger than PAST_FETCH_AGE_H. With the newest
# nowcast hour one to two hours behind the clock, that leaves two to three new
# hours to collect, and three to four hours of slack before the oldest
# unarchived hour rolls out of CDIP's six-hour window. A domain whose time axis
# showed nothing new is not asked again for PAST_RECHECK_H. Only the hours the
# archive lacks are requested, so each hour crosses the wire once.
PAST_FETCH_AGE_H = 4.0
PAST_RECHECK_H = 2.0

# The statewide grid plus every county grid CDIP publishes. Together the county
# grids tile the coast continuously from the Mexican border to Oregon, so the
# page can zoom to 100-200 m anywhere rather than only off San Diego. They are
# fetched one at a time, on zoom, so the total on disk is not what any visitor
# downloads.
#
# The 0.002-degree northern grids are ~200 m and the 0.001-degree southern ones
# ~100 m; decim is 1 throughout because these are already the fine products.
DOMAINS = {
    "ca": dict(stem="CA_0.01", label="California", decim=2),
    "dn": dict(stem="DN_0.002", label="Del Norte", decim=1),
    "hu": dict(stem="HU_0.002", label="Humboldt", decim=1),
    "mn": dict(stem="M_0.002", label="Mendocino", decim=1),
    "sn": dict(stem="SN_0.002", label="Sonoma", decim=1),
    "ma": dict(stem="MA_0.002", label="Marin", decim=1),
    "sf": dict(stem="SF_0.002", label="San Francisco", decim=1),
    "sm": dict(stem="SM_0.002", label="San Mateo", decim=1),
    "sc": dict(stem="SC_0.002", label="Santa Cruz", decim=1),
    "mo": dict(stem="MO_0.002", label="Monterey", decim=1),
    "sl": dict(stem="SL_0.002", label="San Luis Obispo", decim=1),
    "sb": dict(stem="B_0.001", label="Santa Barbara", decim=1),
    "ve": dict(stem="VE_0.001", label="Ventura", decim=1),
    "la": dict(stem="L_0.001", label="Los Angeles", decim=1),
    "oc": dict(stem="OC_0.001", label="Orange", decim=1),
    "sd": dict(stem="D_0.001", label="San Diego", decim=1),
}


def log(msg: str) -> None:
    print(f"[build] {msg}", file=sys.stderr, flush=True)


def is_denial(exc: BaseException) -> bool:
    """True if THREDDS refused us rather than failed.

    CDIP fronts THREDDS with an abuse filter that answers a blocked source with
    a JSON body ({"error": "Access Denied", ...}) where the DAP client expects a
    DDS. netCDF surfaces that as an authorization failure, errno -78, which is
    worth separating from a genuine server error: a 500 clears in seconds, a
    block does not, and retrying hard against one only deepens it.
    """
    return "Authorization failure" in str(exc) or "[Errno -78]" in str(exc)


def open_with_retry(url: str, tries: int = 4, delay: float = 5.0) -> nc.Dataset:
    """THREDDS intermittently 500s under load; a couple of retries is enough.

    A denial gets a different schedule. Five seconds is the right wait for a
    server hiccup and the wrong one for an abuse filter, so back off to minutes
    and give up sooner: the caller keeps the previous payload for this domain
    rather than the run failing outright.
    """
    denials = 0
    for attempt in range(1, tries + 1):
        try:
            return nc.Dataset(url)
        except OSError as exc:
            if is_denial(exc):
                denials += 1
                if denials > len(DENIAL_BACKOFF):
                    raise
                wait = DENIAL_BACKOFF[denials - 1]
                wait *= 1.0 + 0.25 * random.random()   # jitter, against a synchronized retry storm
                log(f"  THREDDS denied the request, retry {denials}/{len(DENIAL_BACKOFF)} in {wait:.0f}s")
            else:
                if attempt == tries:
                    raise
                wait = delay
                log(f"  open failed ({exc.__class__.__name__}), retry {attempt}/{tries - 1} in {wait:.0f}s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def fetch(stem: str, decim: int):
    """Merge nowcast + forecast onto one strictly increasing time axis."""
    lat = lon = depth = None
    frames: dict[int, dict[str, np.ndarray]] = {}

    for kind in ("nowcast", "forecast"):
        url = f"{THREDDS}/{stem}_{kind}.nc"
        log(f"  reading {stem}_{kind}.nc")
        d = open_with_retry(url)
        try:
            if lat is None:
                lat = np.asarray(d["metaLatitude"][:])[::decim]
                lon = np.asarray(d["metaLongitude"][:])[::decim]
                depth = d["metaWaterDepth"][::decim, ::decim]

            times = np.asarray(d["waveTime"][:]).astype(np.int64)
            hs = d["waveHs"][:, ::decim, ::decim]
            tp = d["waveTp"][:, ::decim, ::decim]
            dp = d["waveDp"][:, ::decim, ::decim]

            for k, t in enumerate(times):
                # Nowcast wins on overlap: it is the analysis, not a projection.
                if int(t) in frames and kind == "forecast":
                    continue
                frames[int(t)] = {"hs": hs[k], "tp": tp[k], "dp": dp[k],
                                  "nowcast": kind == "nowcast"}
        finally:
            d.close()

    order = sorted(frames)
    log(f"  {len(order)} unique frames")
    return lat, lon, depth, order, frames


SHORE_DEPTH = 20.0   # m; boundary shallower than this is coastline
EDGE_FADE_CELLS = 18  # ramp width for the domain-edge alpha fade


def classify_boundary(wet: np.ndarray, depth: np.ndarray):
    """Separate the coastline from the model-domain edge, by depth.

    A flood fill cannot do this: the MOP domains are staircases of nested
    boxes, and at every step corner the offshore padding abuts the continent
    directly, so a fill seeded from either edge leaks into the other region.

    Depth separates them cleanly and physically. The mask boundary is the
    coast wherever the water is shallow, and the edge of the model domain
    wherever it is deep -- MOP is a nearshore model, so it simply stops at a
    few hundred meters. That gives the page a real coastline to draw, and a
    distance ramp to dissolve the fur into the background at the domain edge
    instead of cutting it off along a visible staircase.

    Returns (shore, edge_dist) over wet cells only.
    """
    dry = ~wet
    nbr_dry = np.zeros_like(dry)
    nbr_dry[:-1, :] |= dry[1:, :]
    nbr_dry[1:, :] |= dry[:-1, :]
    nbr_dry[:, :-1] |= dry[:, 1:]
    nbr_dry[:, 1:] |= dry[:, :-1]
    # Grid border counts as a boundary too, or the fur runs off the edge hard.
    nbr_dry[0, :] = nbr_dry[-1, :] = True
    nbr_dry[:, 0] = nbr_dry[:, -1] = True

    boundary = wet & nbr_dry
    shore = boundary & (depth < SHORE_DEPTH)
    edge = boundary & ~shore

    # Euclidean distance from the domain edge, in cells, capped at the ramp
    # width. Cheap and visually indistinguishable from a geodesic distance at
    # this scale.
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(~edge)
    dist = np.clip(dist, 0, EDGE_FADE_CELLS) / EDGE_FADE_CELLS

    return shore, dist


def quantize(a: np.ndarray, vmax: float, vmin: float = 0.0) -> np.ndarray:
    x = (np.asarray(a, dtype=np.float64) - vmin) / (vmax - vmin)
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def build(domain_id: str, out_dir: pathlib.Path) -> dict:
    cfg = DOMAINS[domain_id]
    log(f"{domain_id}: {cfg['stem']} (decim {cfg['decim']})")
    lat, lon, depth, order, frames = fetch(cfg["stem"], cfg["decim"])

    ny, nx = len(lat), len(lon)
    # A cell is usable only where every frame has data; the model footprint is
    # static in practice, but an all-frames AND makes that assumption explicit
    # rather than trusting frame 0.
    wet = np.ones((ny, nx), dtype=bool)
    for t in order:
        wet &= ~np.ma.getmaskarray(frames[t]["hs"])
        wet &= ~np.ma.getmaskarray(frames[t]["dp"])
    nwet = int(wet.sum())
    if nwet == 0:
        raise RuntimeError(f"{domain_id}: no wet cells survived the all-frames mask")

    dep = np.clip(np.ma.filled(depth, 1e9), 1.0, None)
    shore, edge_dist = classify_boundary(wet, dep)
    log(f"  grid {ny}x{nx}, wet {nwet} ({100 * nwet / wet.size:.1f}%), "
        f"shore cells {int(shore.sum())}")

    chunks: list[bytes] = [wet.astype(np.uint8).tobytes()]
    chunks.append(shore[wet].astype(np.uint8).tobytes())
    chunks.append(np.clip(np.round(edge_dist[wet] * 255), 0, 255).astype(np.uint8).tobytes())
    chunks.append(quantize(np.log10(np.clip(dep, 1.0, 1e4))[wet],
                           DEPTH_LOG_MAX, DEPTH_LOG_MIN).tobytes())

    clipped = 0
    for t in order:
        f = frames[t]
        hs_wet = np.ma.filled(f["hs"], 0.0)[wet]
        clipped += int((hs_wet > HS_MAX).sum())
        chunks.append(quantize(hs_wet, HS_MAX).tobytes())
        chunks.append(quantize(np.ma.filled(f["tp"], 0.0)[wet], TP_MAX).tobytes())
        chunks.append(quantize(np.ma.filled(f["dp"], 0.0)[wet] % 360.0, DP_MAX).tobytes())

    if clipped:
        log(f"  WARNING: {clipped} Hs samples above HS_MAX = {HS_MAX} m were clipped")
    raw = b"".join(chunks)
    packed = gzip.compress(raw, compresslevel=9)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{domain_id}.bin.gz").write_bytes(packed)

    # Percentiles over the whole window give the page a sensible default color
    # range without it having to scan the payload -- and without a fixed range
    # that washes out a small summer swell or clips a winter one.
    all_hs = np.concatenate([np.ma.filled(frames[t]["hs"], np.nan)[wet] for t in order])
    hs_lo, hs_hi = np.nanpercentile(all_hs, [2, 98])

    meta = {
        "id": domain_id,
        "label": cfg["label"],
        "source": f"{cfg['stem']} nowcast+forecast",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "grid": {
            "nx": nx, "ny": ny,
            # Cell centers; lat/lon are ascending in the CDIP files.
            "lon0": float(lon[0]), "dlon": float(lon[1] - lon[0]),
            "lat0": float(lat[0]), "dlat": float(lat[1] - lat[0]),
        },
        "nwet": nwet,
        "times": [int(t) for t in order],
        "vars": {
            "hs": {"max": HS_MAX, "unit": "m", "p2": float(hs_lo), "p98": float(hs_hi)},
            "tp": {"max": TP_MAX, "unit": "s"},
            "dp": {"max": DP_MAX, "unit": "deg"},
            "depth": {"logMin": DEPTH_LOG_MIN, "logMax": DEPTH_LOG_MAX, "unit": "m"},
        },
        "shoreDepth": SHORE_DEPTH,
        "edgeFadeCells": EDGE_FADE_CELLS,
        "bytes": {"raw": len(raw), "gz": len(packed)},
    }
    (out_dir / f"{domain_id}.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"  wrote {len(packed) / 1e6:.2f} MB gz (from {len(raw) / 1e6:.2f} MB raw)")
    nowcast = [t for t in order if frames[t].get("nowcast")]
    if nowcast:
        try:
            update_past(domain_id, out_dir, frames, nowcast, order[0], wet.shape)
        except Exception as exc:
            # The archive is an extra; losing it must not cost the live field
            # its refresh. Say so loudly, since the page will then simply show
            # less history than it should.
            log(f"  past archive NOT updated ({exc.__class__.__name__}: {exc})")
    return meta


def update_past(domain_id: str, out_dir: pathlib.Path, frames: dict, nowcast: list,
                live_t0: int, shape: tuple) -> None:
    """Fold this run's nowcast hours into the rolling archive of the last PAST_H.

    The archive keeps its own mask: every cell that has had a nowcast value in
    any archived hour. It cannot borrow the live payload's mask, because that
    one is an AND over the forecast frames too and moves by a few dozen cells
    from run to run (135,907, 135,923 and 135,927 wet cells in three San Diego
    builds), which would discard the archive at almost every run. A cell that
    is dry in one hour is stored with tp = 0, which the page reads as no value.

    Frames already on disk are scattered onto the grown mask and kept; this
    run's frames win on overlap. Frames from before live_t0 - PAST_H are
    dropped. A change of grid shape or quantization starts the archive again,
    since nothing stored over the old one can be placed on the new one. The
    current nowcast hours are kept even though the live payload carries them
    too: they become the past at the next run, and by then they exist nowhere
    upstream.
    """
    pdir = out_dir / "past"
    jpath, bpath = pdir / f"{domain_id}.json", pdir / f"{domain_id}.bin.gz"
    ny, nx = shape
    ncell = ny * nx
    ranges = {"hs": HS_MAX, "tp": TP_MAX, "dp": DP_MAX}

    def has_value(f):
        return ~(np.ma.getmaskarray(f["hs"]) | np.ma.getmaskarray(f["tp"])
                 | np.ma.getmaskarray(f["dp"]))

    cur = np.zeros(shape, bool)
    for t in nowcast:
        cur |= has_value(frames[t])

    old_mask, old = None, {}
    if jpath.exists() and bpath.exists():
        meta = json.loads(jpath.read_text())
        raw = gzip.decompress(bpath.read_bytes())
        if meta.get("nx") == nx and meta.get("ny") == ny and meta.get("ranges") == ranges:
            old_mask = np.frombuffer(raw, np.uint8, ncell).reshape(shape).astype(bool)
            n_old = int(old_mask.sum())
            body = np.frombuffer(raw, np.uint8, offset=ncell)
            if body.size != 3 * n_old * len(meta["times"]):
                raise RuntimeError(f"archive is {body.size} B of frames, expected "
                                   f"{3 * n_old * len(meta['times'])} B")
            body = body.reshape(len(meta["times"]), 3, n_old)
            old = {int(t): body[k] for k, t in enumerate(meta["times"])}
        else:
            log(f"  past archive for {domain_id} has another grid shape or scale; "
                f"starting it again")

    mask = cur if old_mask is None else (cur | old_mask)
    npast = int(mask.sum())
    keep: dict[int, np.ndarray] = {}

    if old:
        # Old cells, in row-major order, land where they sit within the union.
        at = old_mask[mask]
        for t, fr in old.items():
            a = np.zeros((3, npast), np.uint8)
            a[:, at] = fr
            keep[t] = a

    for t in nowcast:
        f = frames[t]
        ok = has_value(f)[mask]
        a = np.zeros((3, npast), np.uint8)
        a[0] = quantize(np.ma.filled(f["hs"], 0.0)[mask], HS_MAX)
        # Clamp a real value off 0 so that 0 is free to mean "no value".
        a[1] = np.maximum(quantize(np.ma.filled(f["tp"], 0.0)[mask], TP_MAX), 1)
        a[2] = quantize(np.ma.filled(f["dp"], 0.0)[mask] % 360.0, DP_MAX)
        a[:, ~ok] = 0
        keep[int(t)] = a

    cutoff = live_t0 - int(PAST_H * 3600)
    times = sorted(t for t in keep if t >= cutoff)
    raw = mask.astype(np.uint8).tobytes() + b"".join(keep[t].tobytes() for t in times)

    pdir.mkdir(parents=True, exist_ok=True)
    bpath.write_bytes(gzip.compress(raw, compresslevel=9))
    jpath.write_text(json.dumps({
        "id": domain_id, "nx": nx, "ny": ny, "npast": npast, "ranges": ranges,
        "pastHours": PAST_H,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "times": times,
    }, indent=1) + "\n")
    behind = sum(1 for t in times if t < live_t0)
    log(f"  past archive: {behind} h behind the live window "
        f"({len(times)} frames over {npast} cells, {bpath.stat().st_size / 1e6:.2f} MB gz)")


def past_only(domains, out_dir: pathlib.Path, pace: float, now: float | None = None) -> int:
    """Fold any nowcast hours the archive lacks into it, without a full rebuild.

    GitHub fires the six-hourly schedule about twice a day (2026-11-25 to
    2026-12-01: runs 12 to 18 h apart), and every hour that rolls out of CDIP's
    six-hour nowcast between two runs is lost for good. This pass runs hourly
    and is cheap when there is nothing to do: it decides from the archive on
    disk alone whether a domain needs asking, then reads that domain's time
    axis and only the hours newer than its archive.

    Trimming is against the live payload on disk (data/<id>.json), the one the
    page will pair the archive with, not against the newest nowcast hour.
    Returns the number of domains whose archive grew.
    """
    now = time.time() if now is None else now
    grown = asked = denied_in_a_row = 0
    for k in domains:
        cfg = DOMAINS[k]
        jpath = out_dir / "past" / f"{k}.json"
        meta = json.loads(jpath.read_text()) if jpath.exists() else {}
        if meta.get("ranges") != {"hs": HS_MAX, "tp": TP_MAX, "dp": DP_MAX}:
            meta = {}                       # update_past will start it again
        times = meta.get("times") or []
        newest = max(times) if times else 0
        if newest >= now - PAST_FETCH_AGE_H * 3600:
            log(f"{k}: archive current to {time.strftime('%H:%M', time.gmtime(newest))} UTC, not asking")
            continue
        if now - meta.get("idleCheckAt", 0) < PAST_RECHECK_H * 3600:
            log(f"{k}: nothing new at the last check, not asking again yet")
            continue
        if denied_in_a_row >= DENIAL_GIVE_UP_AFTER:
            log(f"{k}: skipped, CDIP is refusing this runner")
            continue
        if pace > 0 and asked:
            time.sleep(pace)
        asked += 1
        try:
            d = open_with_retry(f"{THREDDS}/{cfg['stem']}_nowcast.nc")
        except Exception as err:
            denied_in_a_row = denied_in_a_row + 1 if is_denial(err) else 0
            log(f"{k}: could not open the nowcast ({err.__class__.__name__}: {err})")
            continue
        denied_in_a_row = 0
        try:
            nt = np.asarray(d["waveTime"][:]).astype(np.int64)
            new = [i for i, t in enumerate(nt) if t > newest]
            if not new:
                if meta:
                    meta["idleCheckAt"] = int(now)
                    jpath.write_text(json.dumps(meta, indent=1) + "\n")
                log(f"{k}: nowcast has nothing newer than the archive")
                continue
            i0, dec = new[0], cfg["decim"]
            if new != list(range(i0, len(nt))):
                raise RuntimeError(f"{k}: nowcast time axis is not increasing")
            if newest and nt[i0] - newest > 3600:
                log(f"{k}: {(nt[i0] - newest) // 3600 - 1} h already rolled out of "
                    f"the nowcast; the archive keeps them as a gap")
            hs = d["waveHs"][i0:, ::dec, ::dec]
            tp = d["waveTp"][i0:, ::dec, ::dec]
            dp = d["waveDp"][i0:, ::dec, ::dec]
        finally:
            d.close()
        frames = {int(nt[i0 + j]): {"hs": hs[j], "tp": tp[j], "dp": dp[j]}
                  for j in range(len(new))}
        live = out_dir / f"{k}.json"
        live_t0 = (json.loads(live.read_text())["times"][0] if live.exists()
                   else int(nt[0]))
        log(f"{k}: {len(new)} new nowcast hour(s)")
        update_past(k, out_dir, frames, sorted(frames), live_t0, hs.shape[1:])
        grown += 1
    return grown


def payload_age_h(domains, out_dir: pathlib.Path) -> float | None:
    """Hours since the oldest payload on disk was built, None if unknowable.

    Reads each domain's own `generated` stamp rather than a file mtime: a
    checkout and a cache restore both rewrite mtimes, so the stamp written
    inside the payload is the only record of when those values were fetched.
    """
    oldest = None
    for d in domains:
        meta = out_dir / f"{d}.json"
        if not meta.exists():
            return None
        stamp = json.loads(meta.read_text()).get("generated")
        if not stamp:
            return None
        try:
            built = calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))
        except ValueError:
            return None
        oldest = built if oldest is None else min(oldest, built)
    return None if oldest is None else (time.time() - oldest) / 3600.0


def sweep(domains, out_dir: pathlib.Path, strict: bool, pace: float):
    """One pass over the domains. Returns (built, stale, refused_outright).

    A domain that cannot be rebuilt keeps whatever payload is already on disk,
    and the pass carries on. The alternative -- aborting -- takes the whole
    site down over one upstream refusal, and there is nothing dishonest about
    serving the older file: the page dates every domain from its own time axis,
    so a stale payload shows up as "stale - N h" on its own.

    `refused_outright` distinguishes a blocked source address, where nothing
    was rebuilt and every failure was a refusal, from a build that broke.
    """
    built, stale = [], []
    denied = asked = denied_in_a_row = 0
    for d in domains:
        exc = None
        if denied_in_a_row >= DENIAL_GIVE_UP_AFTER:
            log(f"{d}: skipped, CDIP is refusing this runner")
            denied += 1
        else:
            if pace > 0 and asked:
                time.sleep(pace)
            asked += 1
            try:
                built.append(build(d, out_dir))
                denied_in_a_row = 0
                continue
            except Exception as err:
                exc = err
                if is_denial(err):
                    denied += 1
                    denied_in_a_row += 1
                else:
                    denied_in_a_row = 0

        prev = out_dir / f"{d}.json"
        if strict or not prev.exists():
            if exc is not None:
                raise exc
            raise RuntimeError(f"{d}: no previous payload to fall back on")
        if exc is not None:
            log(f"{d}: rebuild failed ({exc.__class__.__name__}: {exc})")
        log(f"{d}: keeping the payload already on disk")
        built.append(json.loads(prev.read_text()))
        stale.append(d)
        if exc is not None and denied_in_a_row == DENIAL_GIVE_UP_AFTER:
            log(f"{DENIAL_GIVE_UP_AFTER} domains refused in a row; "
                f"keeping the rest at their previous build without asking again")

    refused = len(stale) == len(domains) and denied == len(stale) and bool(stale)
    return built, stale, refused


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=list(DOMAINS))
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parent.parent / "data")
    ap.add_argument("--strict", action="store_true",
                    help="fail the run if any domain cannot be rebuilt, instead "
                         "of keeping that domain's previous payload")
    ap.add_argument("--pace", type=float, default=DOMAIN_PACE_S,
                    help=f"seconds to wait between domains (default "
                         f"{DOMAIN_PACE_S:.0f}); 0 for a local rebuild in a hurry")
    ap.add_argument("--refusal-retry-wait", type=float, default=REFUSAL_RETRY_WAIT,
                    help=f"seconds to wait before one more pass when CDIP refuses "
                         f"every domain (default {REFUSAL_RETRY_WAIT:.0f}); 0 to "
                         f"give up after the first pass")
    ap.add_argument("--past-only", action="store_true",
                    help="only add nowcast hours the past archive lacks; no "
                         "payload rebuild, and no request for a domain whose "
                         "archive is recent (see past_only)")
    args = ap.parse_args()

    if args.past_only:
        n = past_only(args.domains, args.out, min(args.pace, 5.0))
        log(f"done: {n} archive(s) grew")
        return 0

    built, stale, refused = sweep(args.domains, args.out, args.strict, args.pace)
    if refused and args.refusal_retry_wait > 0:
        log(f"every domain refused; waiting {args.refusal_retry_wait / 60:.0f} min "
            f"for the block to clear, then one more pass")
        time.sleep(args.refusal_retry_wait)
        built, stale, refused = sweep(args.domains, args.out, args.strict, args.pace)

    if stale and len(stale) == len(args.domains):
        # Nothing was rebuilt, so index.json is left alone: its "generated"
        # stamp belongs to the build that actually produced these payloads,
        # and rewriting it here would claim a refresh that did not happen.
        log(f"every domain failed to rebuild: {' '.join(stale)}")
        if not refused:
            return 1
        age = payload_age_h(args.domains, args.out)
        if age is None:
            log("the payloads on disk carry no build stamp, so their age cannot "
                "be checked; treating that as past the budget")
            return 1
        if age > STALE_BUDGET_H:
            log(f"CDIP has refused every domain and the payloads on disk are "
                f"{age:.1f} h old, past the {STALE_BUDGET_H:.0f} h budget")
            return 1
        log(f"CDIP refused every domain; the payloads on disk are {age:.1f} h "
            f"old, inside the {STALE_BUDGET_H:.0f} h budget, and deploy unchanged")
        return 3

    def summary(m):
        g = m["grid"]
        # The page needs each domain's footprint and resolution to decide what
        # to load *before* loading it, so carry them in the index.
        return {
            "id": m["id"], "label": m["label"], "source": m["source"],
            "bytes": m["bytes"], "nt": len(m["times"]),
            "dlon": g["dlon"],
            "bbox": {
                "lonMin": g["lon0"], "lonMax": g["lon0"] + g["nx"] * g["dlon"],
                "latMin": g["lat0"], "latMax": g["lat0"] + g["ny"] * g["dlat"],
            },
        }

    index = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "domains": [summary(m) for m in built],
    }
    if stale:
        # Name them in the index so the staleness is legible from the payload
        # itself, not only from a workflow log that expires.
        index["stale"] = stale
    (args.out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    if stale:
        log(f"done, with {len(stale)}/{len(args.domains)} domains kept from the "
            f"previous build: {' '.join(stale)}")
    else:
        log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
