#!/usr/bin/env python3
"""Regression test for how build_data.py behaves when CDIP refuses a request.

On 2026-09-14 two scheduled refreshes failed outright: CDIP's abuse filter
answered the first OPeNDAP open with its "Access Denied" page, netCDF raised
errno -78, and the exception took the whole deploy down. The site then served
whatever Pages held, with no rebuild attempted for six hours. Nothing was wrong
with the other fifteen domains, and nothing was wrong with the payloads already
on disk.

These tests pin the behavior that replaced it: a refusal costs that domain its
refresh, not the run. A refusal of every domain costs the run its refresh and
nothing more, for as long as the payloads on disk stay inside the builder's
staleness budget; past that it is a block that has persisted, and the run
fails. They stub netCDF entirely, so they need no network and run in well under
a second.

    python build/test_denial.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import build_data as B  # noqa: E402

DENIAL = OSError("[Errno -78] NetCDF: Authorization failure: "
                 "'https://thredds.cdip.ucsd.edu/thredds/dodsC/x.nc'")
PLAIN = OSError("[Errno -68] NetCDF: I/O failure")

FAKE_META = {
    "id": None, "label": "stand-in", "source": "previous build",
    "grid": {"nx": 10, "ny": 10, "dlon": 0.01, "dlat": 0.01,
             "lon0": -120.0, "lat0": 33.0},
    "bytes": {"raw": 1, "gz": 1},
    "times": [1_757_000_000, 1_757_003_600],
}


def seed(out: pathlib.Path, domains, age_h: float = 1.0, stamped: bool = True) -> None:
    """Write a previous build's payload for each domain, as a real run leaves.

    `age_h` sets the `generated` stamp the freshness gate reads, so a test can
    put the payloads either side of STALE_BUDGET_H.
    """
    built = time.gmtime(time.time() - age_h * 3600.0)
    for d in domains:
        meta = dict(FAKE_META, id=d)
        if stamped:
            meta["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", built)
        (out / f"{d}.json").write_text(json.dumps(meta))
        (out / f"{d}.bin.gz").write_bytes(b"previous")


def fake_fetch(stem, decim):
    """A minimal successful fetch: one frame on a 10x10 all-wet grid."""
    lat = B.np.linspace(33.0, 33.09, 10)
    lon = B.np.linspace(-120.0, -119.91, 10)
    depth = B.np.ma.masked_array(B.np.full((10, 10), 50.0))
    frame = {k: B.np.ma.masked_array(B.np.ones((10, 10))) for k in ("hs", "tp", "dp")}
    return lat, lon, depth, [1_757_010_000], {1_757_010_000: frame}


def run(out: pathlib.Path, domains, *extra) -> int:
    """Run the builder with pacing and the retry wave off unless asked for.

    Both are timing behavior with their own tests below, and leaving them on
    everywhere would have every other test asserting against stubbed sleeps it
    does not care about.
    """
    sys.argv = ["build_data.py", "--domains", *domains, "--out", str(out),
                "--pace", "0", "--refusal-retry-wait", "0", *extra]
    return B.main()


def test_denial_backoff_is_long_and_bounded(_out):
    """A denial waits minutes, not seconds, and stops after DENIAL_BACKOFF."""
    opens, slept = [], []
    B.time.sleep = slept.append

    class Denied:
        def __init__(self, url):
            opens.append(url)
            raise DENIAL

    B.nc.Dataset = Denied
    try:
        B.open_with_retry("http://example/x.nc")
    except OSError:
        pass
    else:
        raise AssertionError("open_with_retry should have re-raised the denial")

    assert len(opens) == 1 + len(B.DENIAL_BACKOFF), f"{len(opens)} attempts"
    assert len(slept) == len(B.DENIAL_BACKOFF), f"slept {slept}"
    for waited, base in zip(slept, B.DENIAL_BACKOFF):
        # Jittered upward by up to 25%, never below the nominal wait.
        assert base <= waited <= base * 1.25, f"{waited:.0f}s off schedule for {base:.0f}s"
    return f"{len(opens)} attempts, waits {[round(x) for x in slept]} s"


def test_plain_error_keeps_the_fast_retry(_out):
    """A server hiccup is not a block, and must not inherit the long backoff."""
    opens, slept = [], []
    B.time.sleep = slept.append

    class Broken:
        def __init__(self, url):
            opens.append(url)
            raise PLAIN

    B.nc.Dataset = Broken
    try:
        B.open_with_retry("http://example/x.nc")
    except OSError:
        pass
    else:
        raise AssertionError("open_with_retry should have re-raised")

    assert len(opens) == 4, f"{len(opens)} attempts"
    assert slept == [5.0, 5.0, 5.0], f"slept {slept}"
    return f"{len(opens)} attempts, waits {slept} s"


def test_one_refusal_costs_one_domain(out):
    """The other domains rebuild, the refused one keeps its previous payload."""
    doms = ["sd", "oc", "la"]
    seed(out, doms)
    B.time.sleep = lambda _s: None

    def fetch(stem, decim):
        if stem == "OC_0.001":
            raise DENIAL
        return fake_fetch(stem, decim)

    B.fetch = fetch
    rc = run(out, doms)

    assert rc == 0, f"a partial refusal must not fail the run (rc={rc})"
    assert (out / "oc.bin.gz").read_bytes() == b"previous", "oc payload was overwritten"
    assert (out / "sd.bin.gz").read_bytes() != b"previous", "sd was not rebuilt"

    idx = json.loads((out / "index.json").read_text())
    assert idx["stale"] == ["oc"], f"stale list wrong: {idx.get('stale')}"
    assert [d["id"] for d in idx["domains"]] == doms, "a refused domain must stay in the index"
    return f"rc={rc}, stale={idx['stale']}, index intact"


def test_a_blocked_runner_stops_asking(out):
    """Once the source address is blocked, every domain is; do not ask sixteen times."""
    doms = ["sd", "oc", "la", "ve"]
    seed(out, doms, age_h=2.0)
    B.time.sleep = lambda _s: None
    tried = []

    def fetch(stem, decim):
        tried.append(stem)
        raise DENIAL

    B.fetch = fetch
    rc = run(out, doms)

    assert rc == 3, f"a refusal of fresh payloads must exit 3, not {rc}"
    assert len(tried) == B.DENIAL_GIVE_UP_AFTER, f"asked {len(tried)} times: {tried}"
    # Nothing was rebuilt, so the index keeps its old "generated" stamp rather
    # than claiming a build happened at this hour.
    assert not (out / "index.json").exists(), "index.json must not be rewritten"
    return f"rc={rc}, asked {len(tried)} of {len(doms)} domains, index untouched"


def test_a_block_past_the_budget_fails_the_run(out):
    """A refusal is survivable while the payloads are young. Past the budget it is not."""
    doms = ["sd", "oc"]
    seed(out, doms, age_h=B.STALE_BUDGET_H + 6.0)
    B.time.sleep = lambda _s: None

    def fetch(stem, decim):
        raise DENIAL

    B.fetch = fetch
    rc = run(out, doms)

    assert rc == 1, (f"payloads {B.STALE_BUDGET_H + 6:.0f} h old must fail the "
                     f"run, not degrade quietly (rc={rc})")
    assert (out / "sd.bin.gz").read_bytes() == b"previous", "payload was touched"
    return f"rc={rc} at {B.STALE_BUDGET_H + 6:.0f} h, budget {B.STALE_BUDGET_H:.0f} h"


def test_an_unstamped_payload_counts_as_too_old(out):
    """No build stamp, no way to check the age, so do not call it fresh."""
    doms = ["sd", "oc"]
    seed(out, doms, stamped=False)
    B.time.sleep = lambda _s: None

    def fetch(stem, decim):
        raise DENIAL

    B.fetch = fetch
    rc = run(out, doms)

    assert rc == 1, f"an unstamped payload must not pass the freshness gate (rc={rc})"
    return f"rc={rc}"


def test_a_refused_sweep_gets_one_more_pass(out):
    """The blocks are short. Ask once more a quarter hour later before giving up."""
    doms = ["sd", "oc"]
    seed(out, doms, age_h=2.0)
    slept = []
    B.time.sleep = slept.append
    waves = []

    def fetch(stem, decim):
        # Refuse everything asked in the first wave, serve the second.
        if not waves or waves[-1] == 1:
            if len(waves) < B.DENIAL_GIVE_UP_AFTER:
                waves.append(1)
                raise DENIAL
            waves.append(2)
        return fake_fetch(stem, decim)

    B.fetch = fetch
    rc = run(out, doms, "--refusal-retry-wait", "900")

    assert rc == 0, f"the second pass succeeded, so the run must pass (rc={rc})"
    assert 900.0 in slept, f"the builder did not wait out the block: {slept}"
    assert (out / "sd.bin.gz").read_bytes() != b"previous", "sd was not rebuilt"
    idx = json.loads((out / "index.json").read_text())
    assert "stale" not in idx, f"nothing should be stale after a clean pass: {idx.get('stale')}"
    return f"rc={rc}, waited {[round(x) for x in slept]} s, rebuilt on the second pass"


def test_pacing_waits_between_domains_only(out):
    """Pace the sweep, but do not sit idle before the first request."""
    doms = ["sd", "oc", "la"]
    seed(out, doms)
    slept = []
    B.time.sleep = slept.append
    B.fetch = fake_fetch

    rc = run(out, doms, "--pace", "7")

    assert rc == 0, f"rc={rc}"
    assert slept == [7.0, 7.0], f"expected two 7 s pauses for three domains, got {slept}"
    return f"rc={rc}, paused {slept} s across {len(doms)} domains"


def test_strict_still_fails_hard(out):
    """--strict is the local escape hatch: no silent fallback when debugging."""
    seed(out, ["sd"])
    B.time.sleep = lambda _s: None

    def fetch(stem, decim):
        raise DENIAL

    B.fetch = fetch
    try:
        run(out, ["sd"], "--strict")
    except OSError:
        return "denial propagated"
    raise AssertionError("--strict should have propagated the denial")


def test_no_previous_payload_fails_hard(out):
    """Falling back needs something to fall back to; an empty dir must not pass."""
    B.time.sleep = lambda _s: None

    def fetch(stem, decim):
        raise DENIAL

    B.fetch = fetch
    try:
        run(out, ["sd"])
    except OSError:
        return "denial propagated"
    raise AssertionError("a refusal with no previous payload should have raised")


# ---------------------------------------------------------- past archive
#
# The archive is the only copy of the gridded nowcast older than six hours, so
# these pin what it keeps, in what order, and what it refuses to splice.

HOUR = 3600
BASE = 1_757_000_000 - 1_757_000_000 % HOUR


def hs_at(t: int) -> float:
    """A value that names its own hour, so a frame filed under the wrong time
    shows up as the wrong number rather than as a plausible field."""
    return ((t - BASE) // HOUR % 60) * 0.1


def cycle_fetch(run_t0: int, dry_col=None, n: int = 10):
    """A run whose nowcast is the six hours from run_t0, then two forecast steps.

    Matches the upstream shape: hourly nowcast, 6-hourly forecast, nowcast and
    forecast overlapping at nothing. `dry_col` masks one column, to change the
    wet mask between runs without changing how many cells are wet.
    """
    def fetch(stem, decim):
        lat = B.np.linspace(33.0, 33.09, 10)
        lon = B.np.linspace(-120.0, -120.0 + 0.01 * (n - 1), n)
        depth = B.np.ma.masked_array(B.np.full((10, n), 50.0))
        frames = {}
        steps = [(run_t0 + k * HOUR, True) for k in range(6)]
        steps += [(run_t0 + (6 + 6 * k) * HOUR, False) for k in range(2)]
        for t, now in steps:
            m = B.np.zeros((10, n), bool)
            if dry_col is not None:
                m[:, dry_col] = True
            f = {k: B.np.ma.masked_array(B.np.full((10, n), v), mask=m)
                 for k, v in (("hs", hs_at(t)), ("tp", 12.0), ("dp", 270.0))}
            f["nowcast"] = now
            frames[t] = f
        return lat, lon, depth, [t for t, _ in steps], frames
    return fetch


def read_past(out: pathlib.Path, d: str = "sd"):
    """Decode the archive into {time: (3, ny, nx)} with -1 where it holds nothing."""
    meta = json.loads((out / "past" / f"{d}.json").read_text())
    raw = B.gzip.decompress((out / "past" / f"{d}.bin.gz").read_bytes())
    ny, nx = meta["ny"], meta["nx"]
    mask = B.np.frombuffer(raw, B.np.uint8, ny * nx).reshape(ny, nx).astype(bool)
    n = int(mask.sum())
    body = B.np.frombuffer(raw, B.np.uint8, offset=ny * nx).reshape(-1, 3, n)
    grids = {}
    for k, t in enumerate(meta["times"]):
        g = B.np.full((3, ny, nx), -1, int)
        g[:, mask] = body[k]
        g[:, (g[1] == 0)] = -1          # tp == 0: no value that hour
        grids[t] = g
    hs = {t: int(g[0, 0, 5]) for t, g in grids.items()}
    return meta, hs, grids


def run_cycles(out, starts, dry_cols=None, sizes=None):
    B.time.sleep = lambda _s: None
    for i, t0 in enumerate(starts):
        B.fetch = cycle_fetch(t0, (dry_cols or {}).get(i), (sizes or {}).get(i, 10))
        rc = run(out, ["sd"])
        assert rc == 0, f"cycle {i} rc={rc}"


def test_past_keeps_every_nowcast_hour_in_place(out):
    """Two runs six hours apart leave twelve hourly frames, each at its own time."""
    run_cycles(out, [BASE, BASE + 6 * HOUR])
    meta, hs, _ = read_past(out)
    want = [BASE + k * HOUR for k in range(12)]
    assert meta["times"] == want, f"times {[(t - BASE) // HOUR for t in meta['times']]}"
    # Hand-derived: hour k carries Hs = 0.1 k m, quantized against HS_MAX.
    bad = [(t - BASE) // HOUR for t in want
           if hs[t] != round(hs_at(t) / B.HS_MAX * 255)]
    assert not bad, f"hours holding the wrong frame: {bad}"
    return f"{len(want)}/12 hours, each holding its own frame"


def test_past_is_trimmed_to_the_window(out):
    """Older than PAST_H behind the live window goes; nothing inside it does."""
    starts = [BASE + 6 * k * HOUR for k in range(12)]      # 72 h of runs
    run_cycles(out, starts)
    meta, _, _ = read_past(out)
    live_t0 = starts[-1]
    behind = [t for t in meta["times"] if t < live_t0]
    assert behind[0] == live_t0 - int(B.PAST_H) * HOUR, \
        f"oldest frame is {(live_t0 - behind[0]) // HOUR} h back, want {B.PAST_H:.0f}"
    # Hours -PAST_H through -1, one frame each.
    assert len(behind) == int(B.PAST_H), f"{len(behind)} frames behind, want {int(B.PAST_H)}"
    return f"{len(behind)} frames behind the live window, oldest {B.PAST_H:.0f} h back"


def test_a_missed_run_stays_a_gap(out):
    """A refused cycle leaves its six hours missing, never filled in."""
    run_cycles(out, [BASE, BASE + 12 * HOUR])               # the run at +6 h never happened
    meta, _, _ = read_past(out)
    hours = [(t - BASE) // HOUR for t in meta["times"]]
    missing = sorted(set(range(18)) - set(hours))
    assert missing == list(range(6, 12)), f"missing hours {missing}, want 6-11"
    return f"hours {missing[0]}-{missing[-1]} missing, as the skipped run left them"


def test_a_moving_mask_keeps_the_past(out):
    """The wet mask drifts between runs; the archive grows to cover it.

    Run 0 is dry in column 9, run 1 in column 0, so every cell has a value in
    some hour and the two runs disagree about which. Each hour must keep its own
    values where it had them and read as no value where it did not, rather
    than the archive restarting or a dry cell borrowing a neighbor's hour.
    """
    run_cycles(out, [BASE, BASE + 6 * HOUR], dry_cols={0: 9, 1: 0})
    meta, _, g = read_past(out)
    hours = [(t - BASE) // HOUR for t in meta["times"]]
    assert hours == list(range(12)), f"kept hours {hours}, want 0-11"
    assert meta["npast"] == 100, f"archive covers {meta['npast']} cells, want all 100"
    want = lambda t: round(hs_at(t) / B.HS_MAX * 255)
    early, late = BASE + 2 * HOUR, BASE + 8 * HOUR
    checks = {
        "run 0, wet cell": g[early][0, 4, 0] == want(early),
        "run 0, dry column is empty": (g[early][:, :, 9] == -1).all(),
        "run 1, wet cell": g[late][0, 4, 9] == want(late),
        "run 1, dry column is empty": (g[late][:, :, 0] == -1).all(),
    }
    bad = [k for k, ok in checks.items() if not ok]
    assert not bad, f"failed: {bad}"
    return f"12 hours kept across the mask change, {len(checks)}/{len(checks)} cell checks"


def test_a_new_grid_shape_restarts_the_past(out):
    """Frames stored on another grid cannot be placed on this one."""
    run_cycles(out, [BASE, BASE + 6 * HOUR], sizes={1: 12})
    meta, _, _ = read_past(out)
    hours = [(t - BASE) // HOUR for t in meta["times"]]
    assert hours == list(range(6, 12)), f"kept hours {hours} across a grid change"
    return f"restarted at hour {hours[0]} on the {meta['ny']}x{meta['nx']} grid"


# ------------------------------------------------------------ archive-only
#
# GitHub fires the six-hourly schedule about twice a day, and an hour that rolls
# out of CDIP's six-hour nowcast between runs is gone. The hourly --past-only
# pass exists to catch those hours while asking CDIP as little as possible.


class FakeNowcast:
    """A nowcast file holding six hours from run_t0, recording what was read.

    `reads` collects the first time index of every Hs/Tp/Dp slice, so a test
    can tell whether hours the archive already had were requested again.
    """
    opened: list = []

    def __init__(self, run_t0, reads, n=10):
        self.t = B.np.array([run_t0 + k * HOUR for k in range(6)])
        self.reads = reads
        self.n = n

    def __getitem__(self, name):
        if name == "waveTime":
            return self.t
        vals = {"waveHs": [hs_at(int(t)) for t in self.t],
                "waveTp": [12.0] * 6, "waveDp": [270.0] * 6}[name]
        arr = B.np.ma.masked_array(
            B.np.stack([B.np.full((10, self.n), v) for v in vals]))
        reads = self.reads

        class Var:
            def __getitem__(self, key):
                reads.append(key[0].start or 0)
                return arr[key]
        return Var()

    def close(self):
        pass


def serve_nowcast(run_t0, reads, opened):
    def open_(url):
        opened.append(url)
        return FakeNowcast(run_t0, reads)
    return open_


def test_past_only_fills_the_hours_between_runs(out):
    """The gap test's missing run, recovered by two hourly passes in between.

    Full runs at hours 0 and 12 alone leave hours 6-11 missing (see
    test_a_missed_run_stays_a_gap). Passes at +10 h and +15 h, seeing nowcasts
    of hours 4-9 and 9-14, must fill them, request only hours the archive
    lacked, and file each under its own time.
    """
    B.time.sleep = lambda _s: None
    run_cycles(out, [BASE])
    reads, opened = [], []
    B.nc.Dataset = serve_nowcast(BASE + 4 * HOUR, reads, opened)
    B.past_only(["sd"], out, 0, now=BASE + 10 * HOUR)
    first = list(reads)
    B.nc.Dataset = serve_nowcast(BASE + 9 * HOUR, reads, opened)
    B.past_only(["sd"], out, 0, now=BASE + 15 * HOUR)
    second = reads[len(first):]
    run_cycles(out, [BASE + 12 * HOUR])
    meta, hs, _ = read_past(out)
    hours = [(t - BASE) // HOUR for t in meta["times"]]
    assert hours == list(range(18)), f"kept hours {hours}, want 0-17"
    # Hand-derived: nowcast 4-9 against an archive ending at 5 starts at index 2
    # (hour 6); nowcast 9-14 against one ending at 9 starts at index 1 (hour 10).
    assert set(first) == {2} and set(second) == {1}, \
        f"slices started at {first} then {second}, want 2 then 1"
    bad = [(t - BASE) // HOUR for t in meta["times"]
           if hs[t] != round(hs_at(t) / B.HS_MAX * 255)]
    assert not bad, f"hours holding the wrong frame: {bad}"
    return "18/18 hours, 0 re-requested, each holding its own frame"


def test_past_only_asks_nothing_when_current(out):
    """An archive newer than PAST_FETCH_AGE_H means no request at all."""
    B.time.sleep = lambda _s: None
    run_cycles(out, [BASE])                          # archive ends at hour 5
    opened = []
    B.nc.Dataset = serve_nowcast(BASE, [], opened)
    now = BASE + 5 * HOUR + int(B.PAST_FETCH_AGE_H * HOUR) - 60
    B.past_only(["sd"], out, 0, now=now)
    assert not opened, f"opened {len(opened)} file(s) for a current archive"
    B.past_only(["sd"], out, 0, now=now + 120)
    assert len(opened) == 1, f"opened {len(opened)} once past the threshold, want 1"
    return "0 requests at 1 min inside the threshold, 1 at 1 min past it"


def test_past_only_backs_off_when_nothing_new(out):
    """A nowcast that has not moved is not asked again for PAST_RECHECK_H."""
    B.time.sleep = lambda _s: None
    run_cycles(out, [BASE])
    opened = []
    B.nc.Dataset = serve_nowcast(BASE, [], opened)   # still hours 0-5
    t = BASE + 10 * HOUR
    counts = []
    for dt_h in (0, 1, 2.5):
        B.past_only(["sd"], out, 0, now=t + dt_h * HOUR)
        counts.append(len(opened))
    assert counts == [1, 1, 2], f"cumulative opens {counts}, want [1, 1, 2]"
    return "asked at 0 h, not at 1 h, again at 2.5 h"


def test_past_only_stops_asking_a_blocked_runner(out):
    """Refusals in a row end the pass, as they end a full sweep."""
    B.time.sleep = lambda _s: None
    opened = []

    def deny(url):
        opened.append(url)
        raise DENIAL
    B.nc.Dataset = deny
    doms = ["sd", "oc", "la", "ve"]
    B.past_only(doms, out, 0, now=BASE)
    asked = sorted({u.split("/")[-1] for u in opened})
    assert len(asked) == B.DENIAL_GIVE_UP_AFTER, \
        f"asked about {asked}, want {B.DENIAL_GIVE_UP_AFTER} domains"
    return f"{len(asked)}/{len(doms)} domains asked before stopping"


TESTS = [
    test_denial_backoff_is_long_and_bounded,
    test_plain_error_keeps_the_fast_retry,
    test_one_refusal_costs_one_domain,
    test_a_blocked_runner_stops_asking,
    test_a_block_past_the_budget_fails_the_run,
    test_an_unstamped_payload_counts_as_too_old,
    test_a_refused_sweep_gets_one_more_pass,
    test_pacing_waits_between_domains_only,
    test_strict_still_fails_hard,
    test_no_previous_payload_fails_hard,
    test_past_keeps_every_nowcast_hour_in_place,
    test_past_is_trimmed_to_the_window,
    test_a_missed_run_stays_a_gap,
    test_a_moving_mask_keeps_the_past,
    test_a_new_grid_shape_restarts_the_past,
    test_past_only_fills_the_hours_between_runs,
    test_past_only_asks_nothing_when_current,
    test_past_only_backs_off_when_nothing_new,
    test_past_only_stops_asking_a_blocked_runner,
]


def main() -> int:
    real = (B.nc.Dataset, B.fetch, B.time.sleep)
    failed = 0
    for t in TESTS:
        B.nc.Dataset, B.fetch, B.time.sleep = real
        with tempfile.TemporaryDirectory() as tmp:
            try:
                note = t(pathlib.Path(tmp))
            except (Exception, SystemExit) as exc:
                # Not just AssertionError: against the pre-fix builder these
                # tests crash, or argparse exits over a flag that does not
                # exist yet. Either way the behavior is absent, so it is a
                # failure and the remaining tests should still run.
                print(f"FAIL  {t.__name__}: {exc.__class__.__name__}: {exc}")
                failed += 1
            else:
                print(f"ok    {t.__name__}  ({note})")
    B.nc.Dataset, B.fetch, B.time.sleep = real
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
