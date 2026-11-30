#!/usr/bin/env python3
"""Bake the CDIP MOP alongshore hindcast into payloads for the coastal ribbon.

Two tiers, both from the same 11,594 alongshore MOP sites covering all 15
California coastal counties:

  overview   daily samples across the whole 2000 -> present record, via strided
             OPeNDAP. One file per year, loaded on demand.
  event      hourly, denser alongshore sampling, over a ~7-day window around a
             named swell. Events are *derived from the overview*, not asserted
             from memory -- see `events` subcommand.

Direction comes from the band-split wave energy flux, not from Dm. Following
estimateEnergyFlux() in read_MOPline2.m -- the author's MATLAB reader for
these files, not included here -- the flux is

    Fx = sum_band rho g Cg a1 E df        Fy = sum_band rho g Cg b1 E df

evaluated separately over that routine's canonical swell and sea bands. A single
mean direction is smooth but wrong for most of the record: measured at D0586,
sea and swell each carry 30-70% of the flux for 66% of hours while their flux
directions differ by 22 degrees on average. Reproducing the *total*-band flux
direction matches the file's own waveDm to a 1.80 deg mean offset with 1.38 deg
residual, which is the check that the quantity is right; the small remaining
difference is the Cg weighting, which waveDm does not carry.

Time routing reproduces read_MOPline2.m: the hindcast runs to 2025-03-31 23:00
and the alongshore *nowcast* picks up at 2025-04-01 and runs to the present, so
the two together are continuous and gapless. Note this is unlike the gridded
nowcast, which is only a 6-hour buffer.

Usage:
    python build_hindcast.py sites
    python build_hindcast.py overview --years 2000-2026 --stride 8
    python build_hindcast.py events --top 6
    python build_hindcast.py event --slug 2023-01-05 --stride 4
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import json
import math
import os
import pathlib
import re
import sys
import threading
import time
import urllib.request

import netCDF4 as nc
import numpy as np

DODS = "https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/model"
CAT = "https://thredds.cdip.ucsd.edu/thredds/catalog/cdip/model"

G = 9.81
RHO = 1028.0

# Canonical bands from read_MOPline2.m. The 0.0813-0.0900 Hz gap between them is
# deliberate in that routine and is preserved here so this stays consistent with
# the analysis it is meant to accompany.
SWELL_BAND = (0.02, 0.0813)
SEA_BAND = (0.0900, 0.400)

# read_MOPline2.m's tSwitch: last hindcast step is 2025-03-31 23:00 UTC.
TSWITCH = dt.datetime(2025, 4, 1, tzinfo=dt.timezone.utc)

# Fallback Hs scale only, for reading payloads written before the scale was
# derived. pack() now measures each payload's own maximum -- see the note there
# on why two hand-picked ceilings were both wrong.
HS_MAX = 12.0
# The work is entirely THREDDS round-trips -- a one-year build ran at 14% CPU --
# so concurrency is set well above the core count on purpose, but far below what
# the client can drive. CDIP began answering some scheduled runs with its
# abuse-filter page ("Access Denied", errno -78) on 2026-09-14, and 32 readers
# put a few hundred OPeNDAP requests a second onto a shared academic server four
# times a day. Whether that rate is what tripped the filter is unconfirmed, so
# dropping to 8 is a precaution, not a known cure.
#
# It is nearly free, which is the argument for it: measured in CI on the live
# split, 32 readers took 65 s for 2899 sites and 8 took 77 s. Four times the
# concurrency bought 15% of wall time, so most of what those 32 processes were
# doing was queueing behind each other at the far end.
WORKERS = int(os.environ.get("CDIP_WORKERS", "8"))

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[hindcast] {msg}", file=sys.stderr, flush=True)


def here() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ sites


def fetch_site_table() -> dict:
    """Site name + position for all 11,594 alongshore MOP sites, in one request.

    The R_CA_coefficients catalog encodes each site's coordinates in its
    filename (B0001_34.36880-119.47874_ref.nc), and the site set is identical to
    the alongshore stations. Parsing the catalog therefore replaces 11,594
    metadata reads with a single HTTP GET; spot-checked against
    metaLatitude/metaLongitude, the coordinates agree to 0.1 m.
    """
    log("fetching site catalog")
    x = urllib.request.urlopen(f"{CAT}/R_CA_coefficients/catalog.xml", timeout=180).read().decode()
    rows = re.findall(
        r'urlPath="cdip/model/R_CA_coefficients/([A-Z]+)([0-9]+)_(-?[0-9.]+)(-[0-9.]+)_ref\.nc"', x)
    if not rows:
        raise RuntimeError("could not parse the R coefficient catalog")

    region = np.array([r[0] for r in rows])
    number = np.array([int(r[1]) for r in rows])
    lat = np.array([float(r[2]) for r in rows])
    lon = np.array([float(r[3]) for r in rows])
    log(f"  {len(rows)} sites, {len(set(region))} regions")

    order = order_alongshore(region, number, lat)
    return {
        # Site IDs are a fixed five characters, so the zero-padding depends on
        # the length of the region prefix: single-letter regions take four
        # digits (D0586) and two-letter regions three (OC001). The R catalog
        # writes them all four-wide, so reformatting is required here -- getting
        # this wrong silently loses every two-letter region, which is 6,358 of
        # the 11,594 sites.
        "name": [f"{region[i]}{number[i]:0{5 - len(region[i])}d}" for i in order],
        "lat": lat[order],
        "lon": lon[order],
        "region": region[order],
    }


def order_alongshore(region: np.ndarray, number: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Order sites into one continuous north-to-south chain.

    The ribbon is drawn as a connected coastline, so the sites have to be
    sequenced along it. Regions are ordered by latitude; within a region, MOP
    numbering runs along the coast but the sign of that relationship is a
    per-region convention, so it is measured rather than assumed.
    """
    out = []
    regions = sorted(set(region), key=lambda r: -lat[region == r].mean())
    for r in regions:
        idx = np.flatnonzero(region == r)
        idx = idx[np.argsort(number[idx])]
        # Positive correlation between site number and latitude means numbering
        # runs south-to-north, so reverse it to keep the chain heading south.
        if len(idx) > 2 and np.corrcoef(number[idx], lat[idx])[0, 1] > 0:
            idx = idx[::-1]
        out.append(idx)
    return np.concatenate(out)


def write_sites(sites: dict, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lat = sites["lat"].astype(np.float32)
    lon = sites["lon"].astype(np.float32)
    (out / "sites.bin.gz").write_bytes(
        gzip.compress(lat.tobytes() + lon.tobytes(), 9))

    step = np.hypot(np.diff(sites["lat"]) * 111.0,
                    np.diff(sites["lon"]) * 111.0 * np.cos(np.radians(sites["lat"][:-1])))
    (out / "sites.json").write_text(json.dumps({
        "n": len(lat),
        "regions": sorted(set(sites["region"].tolist())),
        "bbox": {"latMin": float(lat.min()), "latMax": float(lat.max()),
                 "lonMin": float(lon.min()), "lonMax": float(lon.max())},
        "medianSpacingKm": float(np.median(step)),
        "names": sites["name"],
    }, indent=1) + "\n")
    log(f"  wrote sites.bin.gz, median alongshore spacing {np.median(step) * 1000:.0f} m")


def load_sites(out: pathlib.Path) -> dict:
    meta = json.loads((out / "sites.json").read_text())
    raw = gzip.decompress((out / "sites.bin.gz").read_bytes())
    n = meta["n"]
    lat = np.frombuffer(raw, np.float32, n, 0)
    lon = np.frombuffer(raw, np.float32, n, 4 * n)
    return {"meta": meta, "lat": lat, "lon": lon, "name": meta["names"]}


# ------------------------------------------------------------------ physics


def wavenumber(f: np.ndarray, h: float) -> np.ndarray:
    """Guo (2002) explicit fit to the linear dispersion relation, ~0.75% error."""
    om = 2 * np.pi * f
    x = om * np.sqrt(h / G)
    beta = 2.4908
    kh = x ** 2 * (1 - np.exp(-(x ** beta))) ** (-1 / beta)
    return kh / h


def group_speed(f: np.ndarray, h: float) -> np.ndarray:
    k = wavenumber(f, h)
    om = 2 * np.pi * f
    kh = np.clip(k * h, 1e-6, 20.0)
    n = 0.5 * (1 + 2 * kh / np.sinh(2 * kh))
    return om / k * n


def band_flux(E, a1, b1, f, df, cg, band):
    """Hs and energy-flux direction over one frequency band.

    Returns (hs, dir_deg). Direction is the compass bearing the energy is
    coming FROM, matching the convention of waveDp and waveDm.
    """
    i = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    w = (cg[i] * df[i])[None, :]
    fx = np.sum(w * a1[:, i] * E[:, i], axis=1)
    fy = np.sum(w * b1[:, i] * E[:, i], axis=1)
    m0 = np.sum(E[:, i] * df[i][None, :], axis=1)
    hs = 4.0 * np.sqrt(np.clip(m0, 0, None))
    ang = np.degrees(np.arctan2(fy, fx)) % 360.0
    return hs, ang


# ------------------------------------------------------------------ fetch


def read_site_live(name: str, t0: dt.datetime, t1: dt.datetime):
    """Read the live window from the alongshore *forecast* file alone.

    That file spans roughly now-3d to now+6d, so it covers the whole live window
    on its own -- no hindcast/nowcast merge, and no seam to get wrong. This is
    the only MOP product that carries per-frequency energy and the a1/b1
    directional moments over the present, which is what makes a sea/swell split
    possible at all: the gridded products publish bulk Hs/Tp/Dp/Ta only.
    """
    d = nc.Dataset(f"{DODS}/MOP_alongshore/{name}_forecast.nc")
    try:
        tv = np.asarray(d["waveTime"][:]).astype(np.int64)
        sel = np.flatnonzero((tv >= t0.timestamp()) & (tv <= t1.timestamp()))
        if not len(sel):
            return None
        sl = slice(int(sel[0]), int(sel[-1]) + 1)
        freq = np.asarray(d["waveFrequency"][:], dtype=float)
        fb = np.asarray(d["waveFrequencyBounds"][:], dtype=float)
        return (
            tv[sl],
            np.ma.filled(d["waveEnergyDensity"][sl, :], 0.0).astype(np.float32),
            np.ma.filled(d["waveA1Value"][sl, :], 0.0).astype(np.float32),
            np.ma.filled(d["waveB1Value"][sl, :], 0.0).astype(np.float32),
            freq, np.abs(fb[:, 1] - fb[:, 0]),
            float(np.ravel(d["metaWaterDepth"][:])[0]),
        )
    finally:
        d.close()


def read_site(name: str, t0: dt.datetime, t1: dt.datetime, stride: int, bulk: bool = False):
    """Read one site over [t0, t1], spanning the hindcast/nowcast handoff.

    Mirrors the routing in read_MOPline2.m rather than reinventing it: the
    hindcast covers everything before 2025-04-01 and the alongshore nowcast
    everything after, with no gap between them.

    With `bulk`, also returns the file's own waveHs, waveTp and waveDp, as a
    trailing (hs, tp, dp) tuple with NaN where the file has no value. Those are
    the quantities the live grids carry, so the hindcast can be colored by the
    same three things the live field is.
    """
    pieces = []
    plan = []
    if t0 < TSWITCH:
        plan.append(("hindcast", t0, min(t1, TSWITCH)))
    if t1 > TSWITCH:
        plan.append(("nowcast", max(t0, TSWITCH), t1))

    depth = None
    freq = df = None
    for kind, a, b in plan:
        d = nc.Dataset(f"{DODS}/MOP_alongshore/{name}_{kind}.nc")
        try:
            tv = np.asarray(d["waveTime"][:]).astype(np.int64)
            sel = np.flatnonzero((tv >= a.timestamp()) & (tv <= b.timestamp()))
            if not len(sel):
                continue
            lo, hi = int(sel[0]), int(sel[-1]) + 1
            sl = slice(lo, hi, stride)
            if freq is None:
                freq = np.asarray(d["waveFrequency"][:], dtype=float)
                fb = np.asarray(d["waveFrequencyBounds"][:], dtype=float)
                # Bounds are (nfreq, 2) here; bandwidths are not constant.
                df = np.abs(fb[:, 1] - fb[:, 0])
                depth = float(np.ravel(d["metaWaterDepth"][:])[0])
            piece = (
                tv[sl],
                np.ma.filled(d["waveEnergyDensity"][sl, :], 0.0).astype(np.float32),
                np.ma.filled(d["waveA1Value"][sl, :], 0.0).astype(np.float32),
                np.ma.filled(d["waveB1Value"][sl, :], 0.0).astype(np.float32),
            )
            if bulk:
                piece += tuple(
                    np.ma.filled(np.ma.masked_invalid(d[v][sl]).astype(np.float32), np.nan)
                    for v in ("waveHs", "waveTp", "waveDp"))
            pieces.append(piece)
        finally:
            d.close()

    if not pieces:
        return None
    t = np.concatenate([p[0] for p in pieces])
    E = np.concatenate([p[1] for p in pieces])
    a1 = np.concatenate([p[2] for p in pieces])
    b1 = np.concatenate([p[3] for p in pieces])
    if bulk:
        return t, E, a1, b1, freq, df, depth, tuple(
            np.concatenate([p[k] for p in pieces]) for k in (4, 5, 6))
    return t, E, a1, b1, freq, df, depth


def site_bands(name, t0, t1, stride, live=False):
    """Per-site band-split Hs and flux direction, or None if the site is empty."""
    got = read_site_live(name, t0, t1) if live else read_site(name, t0, t1, stride)
    if got is None:
        return None
    t, E, a1, b1, f, df, depth = got
    cg = group_speed(f, depth)
    hs_sw, dir_sw = band_flux(E, a1, b1, f, df, cg, SWELL_BAND)
    hs_se, dir_se = band_flux(E, a1, b1, f, df, cg, SEA_BAND)
    return t, hs_sw, dir_sw, hs_se, dir_se


def site_full(name, t0, t1, stride):
    """Bands plus the file's bulk Hs, Tp, Dp and the site depth, or None.

    Returns (t, hs_sw, dir_sw, hs_se, dir_se, hs, tp, dp, depth).
    """
    got = read_site(name, t0, t1, stride, bulk=True)
    if got is None:
        return None
    t, E, a1, b1, f, df, depth, (hs, tp, dp) = got
    cg = group_speed(f, depth)
    hs_sw, dir_sw = band_flux(E, a1, b1, f, df, cg, SWELL_BAND)
    hs_se, dir_se = band_flux(E, a1, b1, f, df, cg, SEA_BAND)
    return t, hs_sw, dir_sw, hs_se, dir_se, hs, tp, dp, depth


def _worker(job):
    """Module-level so it can be pickled to a worker process (see gather)."""
    i, name, t0, t1, stride, live = job
    for attempt in range(3):
        try:
            if live == "full":
                return i, site_full(name, t0, t1, stride)
            return i, site_bands(name, t0, t1, stride, live)
        except Exception as exc:
            if attempt == 2:
                log(f"  {name}: giving up ({exc.__class__.__name__}: {exc})")
                return i, None
            time.sleep(2 + 3 * attempt)


def gather(names, t0, t1, stride, label, live=False):
    """Fetch every site concurrently and align them onto a common time axis.

    Processes, not threads. netCDF4's OPeNDAP backend is not thread-safe --
    concurrent Dataset opens trip over libcurl's global state and fail with
    "a libcurl function was given a bad argument". Separate processes each get
    their own libcurl, and the work is I/O-bound enough that the extra overhead
    does not matter.
    """
    out = [None] * len(names)
    done = [0]
    t_start = time.time()
    jobs = [(i, names[i], t0, t1, stride, live) for i in range(len(names))]

    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for i, res in ex.map(_worker, jobs, chunksize=4):
            out[i] = res
            done[0] += 1
            if done[0] % 200 == 0:
                el = time.time() - t_start
                log(f"  {label}: {done[0]}/{len(names)} sites, {el:.0f}s elapsed, "
                    f"~{el / done[0] * (len(names) - done[0]):.0f}s left")

    ok = [o for o in out if o is not None]
    if not ok:
        raise RuntimeError(f"{label}: every site failed")
    # Fail loudly on wholesale loss. A silent partial result looks like a valid
    # build and renders as a coastline with holes in it, which is much harder to
    # notice later than an exception here.
    lost = 1 - len(ok) / len(names)
    if lost > 0.05:
        raise RuntimeError(
            f"{label}: {lost:.0%} of sites returned nothing ({len(ok)}/{len(names)}). "
            f"Check site-ID padding and THREDDS availability before trusting this.")
    # Sites occasionally differ by a step at the record ends; intersect so every
    # column of the payload refers to the same instant at every site.
    common = ok[0][0]
    for o in ok[1:]:
        common = np.intersect1d(common, o[0], assume_unique=False)
    log(f"  {label}: {len(ok)}/{len(names)} sites, {len(common)} common steps")
    return out, common


def pack(out, common, names):
    """Quantize to uint8 and interleave: hs_sw, dir_sw, hs_se, dir_se per step.

    The Hs scale is measured from the payload, not fixed. Two hand-picked
    ceilings were wrong in a row -- 8 m clipped the January 2023 event, and 12 m
    still clipped 2015-12-11, where Humboldt sites reach 13.99 m -- because a
    few sampled sites say nothing about the extremes across 11,594 of them over
    26 years. Deriving the scale removes the failure mode rather than moving the
    constant, and every payload carries its own scale as meta.hsMax so the page
    never assumes one.
    """
    nt, ns = len(common), len(names)
    arrs = {k: np.zeros((nt, ns), np.uint8) for k in ("hsw", "dsw", "hse", "dse")}
    valid = np.zeros(ns, np.uint8)

    peak = 0.0
    for o in out:
        if o is None:
            continue
        for a in (o[1], o[3]):          # hs_swell, hs_sea
            finite = a[np.isfinite(a)]
            if finite.size:
                peak = max(peak, float(finite.max()))
    # Headroom so the largest sample does not land exactly on 255, and a floor
    # so a calm window does not get an absurdly tight scale.
    hs_max = max(4.0, math.ceil(peak * 1.02 * 2) / 2)
    log(f"  Hs scale: peak {peak:.2f} m -> hsMax {hs_max:.1f} m")

    for j, o in enumerate(out):
        if o is None:
            continue
        t, hsw, dsw, hse, dse = o
        idx = np.searchsorted(t, common)
        idx = np.clip(idx, 0, len(t) - 1)
        if not np.all(t[idx] == common):
            continue          # misaligned axis: drop rather than mis-timestamp
        q = lambda a, m: np.clip(np.round(a / m * 255), 0, 255).astype(np.uint8)
        arrs["hsw"][:, j] = q(np.nan_to_num(hsw[idx]), hs_max)
        arrs["dsw"][:, j] = q(np.nan_to_num(dsw[idx]) % 360, 360.0)
        arrs["hse"][:, j] = q(np.nan_to_num(hse[idx]), hs_max)
        arrs["dse"][:, j] = q(np.nan_to_num(dse[idx]) % 360, 360.0)
        valid[j] = 1

    # Clipping is invisible once quantized -- a saturated Hs still renders as a
    # perfectly plausible strand -- so check for it here rather than discovering
    # it later in a screenshot.
    for key in ("hsw", "hse"):
        col = arrs[key][:, valid.astype(bool)]
        sat = float((col == 255).mean()) if col.size else 0.0
        if sat > 0.001:
            raise RuntimeError(
                f"{key}: {sat:.3%} of samples hit the {hs_max} m quantization "
                f"ceiling, which the derived scale should make impossible. "
                f"Treat this as a bug in the scale derivation.")
        if sat > 0:
            log(f"  note: {key} touches the ceiling in {sat:.4%} of samples")

    chunks = [valid.tobytes()]
    for k in range(nt):
        for a in ("hsw", "dsw", "hse", "dse"):
            chunks.append(arrs[a][k].tobytes())
    return b"".join(chunks), int(valid.sum()), hs_max


def emit(path_stem: pathlib.Path, meta: dict, raw: bytes) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    gz = gzip.compress(raw, 9)
    path_stem.with_suffix(".bin.gz").write_bytes(gz)
    meta["bytes"] = {"raw": len(raw), "gz": len(gz)}
    path_stem.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"  wrote {path_stem.name}: {len(gz) / 1e6:.2f} MB gz "
        f"(from {len(raw) / 1e6:.2f} MB)")


# ------------------------------------------------------------------ products


def build_overview(years, stride, out):
    sites = load_sites(out)
    names = sites["name"][::stride]
    log(f"overview {years[0]}-{years[-1]}: {len(names)} sites (every {stride})")

    index = []
    for y in years:
        t0 = dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc)
        t1 = dt.datetime(y + 1, 1, 1, tzinfo=dt.timezone.utc) - dt.timedelta(hours=1)
        if t0 > dt.datetime.now(dt.timezone.utc):
            break
        # A full 2000-present build is a couple of hours of THREDDS round-trips,
        # so completed years are skipped and the run can simply be restarted.
        done_path = out / "history" / "overview" / f"{y}.json"
        if done_path.exists():
            prev = json.loads(done_path.read_text())
            if prev.get("siteStride") == stride:
                log(f"{y}: already built, skipping")
                index.append({"year": y, "nt": len(prev["times"])})
                continue
        # stride 24 on the hourly axis: one sample per day.
        out_rows, common = gather(names, t0, t1, 24, f"{y}")
        raw, nvalid, hs_max = pack(out_rows, common, names)
        emit(out / "history" / "overview" / str(y), {
            "kind": "overview", "year": y, "siteStride": stride,
            "nsites": len(names), "nvalid": nvalid, "hsMax": hs_max,
            "times": [int(t) for t in common],
        }, raw)
        index.append({"year": y, "nt": len(common)})

    (out / "history" / "overview" / "index.json").write_text(
        json.dumps({"siteStride": stride, "years": index}, indent=1) + "\n")


def pick_events(out, top, min_gap_days=20):
    """Choose events from the overview rather than from memory.

    Ranks days by the statewide 90th-percentile swell-band Hs, so an event has
    to be big along a broad stretch of coast rather than at one exposed site,
    then enforces a minimum separation so one storm does not fill the list.
    """
    root = out / "history" / "overview"
    idx = json.loads((root / "index.json").read_text())
    rows = []
    for y in idx["years"]:
        meta = json.loads((root / f"{y['year']}.json").read_text())
        raw = gzip.decompress((root / f"{y['year']}.bin.gz").read_bytes())
        ns, nt = meta["nsites"], len(meta["times"])
        valid = np.frombuffer(raw, np.uint8, ns, 0).astype(bool)
        body = np.frombuffer(raw, np.uint8, nt * 4 * ns, ns).reshape(nt, 4, ns)
        hsw = body[:, 0, :][:, valid] * meta.get('hsMax', HS_MAX) / 255
        rows += list(zip(meta["times"], np.percentile(hsw, 90, axis=1)))

    rows.sort(key=lambda r: -r[1])
    chosen = []
    for t, v in rows:
        d = dt.datetime.fromtimestamp(t, dt.timezone.utc)
        if all(abs((d - c[0]).days) > min_gap_days for c in chosen):
            chosen.append((d, v))
        if len(chosen) >= top:
            break

    events = [{"slug": d.strftime("%Y-%m-%d"),
               "peak": d.strftime("%Y-%m-%dT%H:%MZ"),
               "statewideHs90": round(float(v), 2)} for d, v in chosen]
    (out / "history" / "events.json").write_text(json.dumps(events, indent=1) + "\n")
    for e in events:
        log(f"  event {e['slug']}  statewide p90 swell Hs = {e['statewideHs90']} m")
    return events


def build_event(slug, stride, out, days=7):
    # Each event is ~11 minutes of THREDDS round-trips, so widening the event
    # list should not rebuild the ones already on disk.
    done = out / "history" / "events" / f"{slug}.json"
    if done.exists() and json.loads(done.read_text()).get("siteStride") == stride:
        log(f"event {slug}: already built, skipping")
        return

    sites = load_sites(out)
    names = sites["name"][::stride]
    peak = dt.datetime.strptime(slug, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    t0 = peak - dt.timedelta(days=days // 2)
    t1 = peak + dt.timedelta(days=days - days // 2)
    log(f"event {slug}: {len(names)} sites (every {stride}), {t0.date()} -> {t1.date()}")

    out_rows, common = gather(names, t0, t1, 1, slug)
    raw, nvalid, hs_max = pack(out_rows, common, names)
    emit(out / "history" / "events" / slug, {
        "kind": "event", "slug": slug, "siteStride": stride,
        "nsites": len(names), "nvalid": nvalid, "hsMax": hs_max,
        "times": [int(t) for t in common],
    }, raw)


def build_live(stride, out, back_h=48, fwd_h=96):
    """Bake the current sea/swell split along the coast.

    The live page's grid can show a 2-D field but not a band split -- the
    gridded products carry only bulk Hs/Tp/Dp/Ta, with no per-frequency energy
    and no directional moments. The alongshore stations do carry spectra, so the
    split has to come from them, drawn as a coastal fringe over the field.

    The window is aligned to the gridded page: 48 hours behind the present,
    matching the archived past the page can put in front of the field, and
    about four days ahead. The alongshore forecast file starts about three days
    back, so the past needs no archive here: it is still upstream. The alongshore forecast reaches ~6 days out, so
    the window fits inside the one file each site already provides; a fringe
    that stopped at the old +16 h would sit frozen on its last frame for most
    of the page's playback.
    """
    sites = load_sites(out)
    names = sites["name"][::stride]
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    t0, t1 = now - dt.timedelta(hours=back_h), now + dt.timedelta(hours=fwd_h)
    log(f"live split: {len(names)} sites (every {stride}), {t0:%m-%d %H:%M} -> {t1:%m-%d %H:%M} UTC")

    out_rows, common = gather(names, t0, t1, 1, "live", live=True)
    raw, nvalid, hs_max = pack(out_rows, common, names)
    emit(out / "live_bands", {
        "kind": "live", "siteStride": stride,
        "nsites": len(names), "nvalid": nvalid, "hsMax": hs_max,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "times": [int(t) for t in common],
    }, raw)


# ------------------------------------------------------- full hindcast views
#
# The live page's style for the hindcast: every site, colored by the same Hs,
# Tp and Dp the live field is, with the sea/swell split alongside. One gather
# per event over all 11,594 sites, then cut into a statewide file and one
# full-resolution file per county, so a visitor zoomed into San Diego fetches
# San Diego's 1,210 sites and nothing else.

# MOP region prefix -> the live page's domain id, so a county file is named
# after the grid it sits under and the page can use one picker for both.
REGION_TO_ID = {
    "DN": "dn", "HU": "hu", "M": "mn", "SN": "sn", "MA": "ma", "SF": "sf",
    "SM": "sm", "SC": "sc", "MO": "mo", "SL": "sl", "B": "sb", "VE": "ve",
    "L": "la", "OC": "oc", "D": "sd",
}
REGION_LABEL = {
    "DN": "Del Norte", "HU": "Humboldt", "M": "Mendocino", "SN": "Sonoma",
    "MA": "Marin", "SF": "San Francisco", "SM": "San Mateo", "SC": "Santa Cruz",
    "MO": "Monterey", "SL": "San Luis Obispo", "B": "Santa Barbara",
    "VE": "Ventura", "L": "Los Angeles", "OC": "Orange", "D": "San Diego",
}
FULL_VARS = ("hs", "tp", "dp", "hsw", "dsw", "hse", "dse")
TP_MAX = 25.5       # s, the grids' own ceiling, so the two pages share a scale


def region_of(name: str) -> str:
    return re.match(r"[A-Z]+", name).group()


def pack_full(rows, common):
    """Quantize the seven per-site series to uint8 over a common time axis.

    Layout after gunzip: uint8 valid[ns], then for each time, each of FULL_VARS
    in order, uint8[ns]. tp == 0 marks a sample the file has no value for; a
    real period is clamped off zero so that 0 stays free to mean that. The Hs
    scale is measured from the payload, as in pack(), and shared by total Hs
    and both bands so the three are directly comparable.
    """
    nt, ns = len(common), len(rows)
    arr = np.zeros((nt, len(FULL_VARS), ns), np.uint8)
    valid = np.zeros(ns, np.uint8)
    depth = [None] * ns

    peak = 0.0
    for o in rows:
        if o is None:
            continue
        for a in (o[5], o[1], o[3]):
            finite = a[np.isfinite(a)]
            if finite.size:
                peak = max(peak, float(finite.max()))
    hs_max = max(4.0, math.ceil(peak * 1.02 * 2) / 2)

    q = lambda a, m: np.clip(np.round(np.nan_to_num(a) / m * 255), 0, 255).astype(np.uint8)
    hs_all = []
    for j, o in enumerate(rows):
        if o is None:
            continue
        t, hsw, dsw, hse, dse, hs, tp, dp, dep = o
        idx = np.clip(np.searchsorted(t, common), 0, len(t) - 1)
        if not np.all(t[idx] == common):
            continue
        hs, tp, dp = hs[idx], tp[idx], dp[idx]
        has = np.isfinite(hs) & np.isfinite(tp) & np.isfinite(dp)
        cols = (q(hs, hs_max), np.maximum(q(tp, TP_MAX), 1), q(dp % 360, 360.0),
                q(hsw[idx], hs_max), q(dsw[idx] % 360, 360.0),
                q(hse[idx], hs_max), q(dse[idx] % 360, 360.0))
        for k, c in enumerate(cols):
            arr[:, k, j] = np.where(has, c, 0)
        valid[j] = 1
        depth[j] = round(float(dep), 1)
        hs_all.append(hs[has])

    for k, name, top in ((0, "hs", hs_max), (1, "tp", TP_MAX)):
        col = arr[:, k, valid.astype(bool)]
        sat = float((col == 255).mean()) if col.size else 0.0
        if sat > 0.001:
            raise RuntimeError(f"{name}: {sat:.3%} of samples hit the {top} ceiling")
        if sat > 0:
            log(f"  note: {name} touches its ceiling in {sat:.4%} of samples")

    hs_cat = np.concatenate(hs_all) if hs_all else np.zeros(1)
    p2, p98 = (float(x) for x in np.percentile(hs_cat, [2, 98]))
    raw = valid.tobytes() + arr.tobytes()
    return raw, {"nvalid": int(valid.sum()), "hsMax": hs_max, "tpMax": TP_MAX,
                 "hsP2": round(p2, 3), "hsP98": round(p98, 3), "depth": depth}


def emit_full(stem: pathlib.Path, head: dict, rows, common, site0, stride):
    raw, extra = pack_full(rows, common)
    meta = dict(head, vars=list(FULL_VARS), site0=site0, siteStride=stride,
                nsites=len(rows), times=[int(t) for t in common], **extra)
    emit(stem, meta, raw)


def build_event_full(slug, out, days=7, regions=None, state_stride=4):
    """One event, every site: a statewide file and one file per county.

    `regions` limits the build to some MOP regions (prefixes), for a quick
    local check; the statewide file is only written when every region is in.
    Restartable: a county already on disk is not fetched again.
    """
    sites = load_sites(out)
    names = sites["name"]
    reg = [region_of(n) for n in names]
    want = sorted(set(reg), key=reg.index) if regions is None else regions
    root = out / "history" / "full" / "events" / slug

    todo = [r for r in want if not (root / f"{REGION_TO_ID[r]}.json").exists()]
    whole = regions is None
    if whole and not (root / "ca.json").exists():
        todo = sorted(set(reg), key=reg.index)   # statewide needs every site
    if not todo:
        log(f"event {slug}: already built, skipping")
        return

    pick = [i for i, r in enumerate(reg) if r in todo]
    peak = dt.datetime.strptime(slug, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    t0 = peak - dt.timedelta(days=days // 2)
    t1 = peak + dt.timedelta(days=days - days // 2)
    log(f"event {slug}: {len(pick)} sites in {len(todo)} region(s), {t0.date()} -> {t1.date()}")

    got, common = gather([names[i] for i in pick], t0, t1, 1, slug, live="full")
    row_of = dict(zip(pick, got))
    head = {"kind": "event", "slug": slug,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    for r in todo:
        if r not in want:
            continue
        idx = [i for i in pick if reg[i] == r]
        # Regions are contiguous in the alongshore order; the page relies on it.
        assert idx == list(range(idx[0], idx[-1] + 1)), f"{r} is not contiguous"
        emit_full(root / REGION_TO_ID[r], dict(head, id=REGION_TO_ID[r], label=REGION_LABEL[r]),
                  [row_of[i] for i in idx], common, idx[0], 1)
    if whole:
        idx = list(range(0, len(names), state_stride))
        emit_full(root / "ca", dict(head, id="ca", label="California"),
                  [row_of[i] for i in idx], common, 0, state_stride)
    write_full_index(out)


def build_years_full(years, out, stride=8):
    """Daily samples (00:00 UTC) per year, statewide only, every `stride` sites."""
    sites = load_sites(out)
    names = sites["name"][::stride]
    root = out / "history" / "full" / "years"
    for y in years:
        stem = root / str(y) / "ca"
        if stem.with_suffix(".json").exists():
            log(f"{y}: already built, skipping")
            continue
        t0 = dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc)
        t1 = dt.datetime(y + 1, 1, 1, tzinfo=dt.timezone.utc) - dt.timedelta(hours=1)
        if t0 > dt.datetime.now(dt.timezone.utc):
            break
        got, common = gather(names, t0, t1, 24, str(y), live="full")
        emit_full(stem, {"kind": "year", "year": y, "id": "ca", "label": "California",
                         "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                  got, common, 0, stride)
    write_full_index(out)


def write_full_index(out):
    """Index every full view on disk, so the page can list what exists.

    Built from the files themselves rather than kept up by hand, which keeps a
    partial or restarted build honest about what it actually holds.
    """
    root = out / "history" / "full"
    ev_meta = {e["slug"]: e for e in json.loads((out / "history" / "events.json").read_text())} \
        if (out / "history" / "events.json").exists() else {}

    def files(d):
        res = {}
        for j in sorted(d.glob("*.json")):
            m = json.loads(j.read_text())
            res[m["id"]] = {"label": m["label"], "nsites": m["nsites"],
                            "siteStride": m["siteStride"], "gz": m["bytes"]["gz"]}
        return res

    events = []
    for d in sorted((root / "events").glob("*/")):
        e = {"slug": d.name, "files": files(d)}
        if d.name in ev_meta:
            e.update(peak=ev_meta[d.name]["peak"], statewideHs90=ev_meta[d.name]["statewideHs90"])
        events.append(e)
    years = [{"year": int(d.name), "files": files(d)} for d in sorted((root / "years").glob("*/"))]
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps({"events": events, "years": years}, indent=1) + "\n")
    log(f"  full index: {len(events)} events, {len(years)} years")


# ------------------------------------------------------------------ cli


def main() -> int:
    global WORKERS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sites", "overview", "events", "event", "live",
                                    "event-full", "years-full", "full-index"])
    ap.add_argument("--regions", nargs="+",
                    help="event-full only: MOP region prefixes to build (e.g. D OC); "
                         "the statewide file is written only when this is omitted")
    ap.add_argument("--years", default="2000-2026")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--slug")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--out", type=pathlib.Path, default=here() / "data")
    ap.add_argument("--workers", type=int, default=WORKERS,
                    help="concurrent THREDDS readers; keep it modest, CDIP is a "
                         "shared server and blocks sources that hammer it")
    a = ap.parse_args()
    WORKERS = a.workers

    if a.cmd == "sites":
        write_sites(fetch_site_table(), a.out)
    elif a.cmd == "overview":
        lo, hi = (int(x) for x in a.years.split("-"))
        build_overview(list(range(lo, hi + 1)), a.stride, a.out)
    elif a.cmd == "events":
        pick_events(a.out, a.top)
    elif a.cmd == "live":
        build_live(a.stride, a.out)
    elif a.cmd == "event":
        if not a.slug:
            ap.error("--slug is required")
        build_event(a.slug, a.stride, a.out)
    elif a.cmd == "event-full":
        slugs = [a.slug] if a.slug else [
            e["slug"] for e in json.loads((a.out / "history" / "events.json").read_text())]
        for slug in slugs:
            build_event_full(slug, a.out, regions=a.regions)
    elif a.cmd == "years-full":
        lo, hi = (int(x) for x in a.years.split("-"))
        build_years_full(list(range(lo, hi + 1)), a.out, a.stride)
    elif a.cmd == "full-index":
        write_full_index(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
