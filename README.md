# The California swell field

Two animated visualizations of CDIP's MOP nearshore wave model, built from the
Scripps THREDDS server. No dependencies, no build step for the front end — plain
ES2020 and canvas.

| page | what it is |
|---|---|
| `index.html` | **Live 2-D field.** Gridded nowcast + forecast over all sixteen grids, statewide at ~2 km, zooming to any county at ~100–200 m. Optional coastal sea/swell fringe. Up to 48 h of archived nowcast behind the live window, and a hindcast mode that shows any of the 20 events at every alongshore site in the same style. |
| `history.html` | **The 2000–present hindcast** as a two-layer coastal fringe: 11,594 alongshore MOP sites, swell and sea drawn separately. 27 years daily plus 20 events hourly. |

Data is CDIP's, which is public; the code and the derived payloads are what this
repo adds. Everything here is reproducible from `build/` against THREDDS.

## What it shows

Strands are traced through the model's peak-direction (Dp) field. In the
geometric-optics limit that makes them **wave rays**, so strand convergence is
refractive focusing rather than a rendering artifact. Strand *speed* is the wave
group velocity, solved per cell from the linear dispersion relation, so strands
slow and crowd as they shoal.

Sixteen grids, fetched one at a time on zoom — 11.9 MB in total, but a visitor
only ever downloads the statewide grid plus whichever county they look at:

| tier | grids | resolution | payload each |
|---|---|---|---:|
| statewide | `CA_0.01`, decimated 2× | ~2 km | 0.51 MB |
| northern counties | `DN` `HU` `M` `SN` `MA` `SF` `SM` `SC` `MO` `SL` | ~200 m | 0.18–0.72 MB |
| southern counties | `B` `VE` `L` `OC` `D` | ~100 m | 0.92–2.54 MB |

Together the county grids tile the coast continuously from the Mexican border to
Oregon.

**A band split is not possible from the grids.** They publish bulk
`Hs/Tp/Dp/Ta` only: the `waveFrequency` dimension is present but no data
variable references it, so there is no per-frequency energy and no
`a1`/`b1` to partition — at any resolution. Publishing spectra on the grid would
cost ~54 MB per time step for San Diego alone and ~4.9 GB per run statewide,
which is presumably why it is not done. The alongshore stations *do* carry
spectra, so the live page's sea/swell fringe is computed there
(`build_hindcast.py live`) and drawn as discrete coastal vectors over the field
rather than blended into it. It updates every three hours, the alongshore
forecast's own cadence.

## Why there is a build step

CDIP's THREDDS server sends no `Access-Control-Allow-Origin` header, so the page
cannot read OPeNDAP directly from the browser. `build/build_data.py` runs
server-side, merges nowcast with forecast onto one time axis, and quantizes
Hs/Tp/Dp to a byte each over a wet-cell mask. The merged axis is not uniform:
the nowcast is hourly, the forecast 6-hourly, which is all the gridded products
publish. The page presents it hourly anyway — clock, readout, and Hs trace
interpolate linearly between the 6-hourly forecast frames, and the footer says
so. Baking interpolated hourly frames into the payloads instead would multiply
every download by roughly five for data the model never produced.

```bash
python build/build_data.py                 # both domains
python build/build_data.py --domains sd    # just San Diego
python build/build_data.py --strict        # do not fall back, fail on any refusal
python build/build_data.py --pace 0 \
    --refusal-retry-wait 0                 # no pacing, no second pass: local debugging
```

Requires `netCDF4`, `numpy`, `scipy`.

CDIP fronts THREDDS with an abuse filter, and it answers a source it objects to
with an "Access Denied" page where the DAP client expects a DDS; netCDF reports
that as errno -78. It first refused this workflow on 2026-09-14, and refused it
again on 09-09 and twice on 09-21: four of the last sixty scheduled runs. The
block follows the runner's address, not the dataset. CDIP answers this laptop
normally during a refusal, and after two consecutive refusals the builder stops
asking rather than working through the other fourteen domains.

A refusal costs that domain its refresh and nothing more: the builder keeps the
payload already on disk, names it under `stale` in `data/index.json`, and
carries on, because the page dates every domain from its own time axis and
shows an old one as `stale · N h` without being told.

A refusal of *every* domain is handled by age rather than by principle. The
builder waits fifteen minutes and sweeps once more, and if that is refused too
it reads the `generated` stamp inside the payloads on disk. Younger than
`STALE_BUDGET_H` (18 h, three missed cycles) it exits **3**: nothing was
rebuilt, the previous payloads deploy unchanged, and the workflow stays green,
because each payload carries four days of forecast and one missed cycle is
invisible to a visitor. Older than that, the block has outlasted what the
forecast window covers, and it exits **1**. `index.json` is left alone either
way, so its `generated` stamp keeps belonging to the build that actually
produced the files.

The sweep pulls roughly 1.1 GB of float32 over DAP, 259 MB of it for Santa
Barbara, four times a day, so `--pace` puts 25 s between domains to keep the
average rate down. Whether the filter keys on rate is a guess; the volume is
measured. `--strict` turns the fallback off, which is what you want when
debugging locally. The behavior is pinned by `build/test_denial.py`, which
stubs netCDF and needs no network.

Two things that do not work, so they are not worth retrying. Identifying the
client to CDIP through `HTTP.USERAGENT` in `.ncrc`, `.daprc` or `.dodsrc` does
nothing: netcdf-c 4.9.2's DAP2 client sends `oc4.9.2` regardless, measured
against a local server that logged the header, from both the working directory
and `$HOME`. Pulling whole files over `fileServer` instead of subsetting over
DAP is far worse, not better: `B_0.001_forecast.nc` alone is 286 MB. If the
blocks ever need a real fix, the paths left are the NetCDF Subset Service,
which is enabled on this server and would be requested with `requests`, headers
and all, or an email to www@cdip.ucsd.edu, which is what the refusal body asks
for.

`.github/workflows/refresh-swell.yml` reruns this every six hours and deploys
the result to Pages as an artifact. Without it the page quietly becomes a
snapshot while still claiming to be live. The rebuilt payloads deliberately
never enter git history — committing them grew the repo by ~50 MB a day. What
`data/` holds in git is a frozen seed so a bare checkout still runs, with the
stale badge reporting the seed's age. Code pushes deploy through the same
workflow, reusing the most recently built payloads from the Actions cache
rather than waiting ~20 minutes on THREDDS.

## Notes on the data

**The gridded products are nowcast + forecast only — there is no gridded
hindcast.** Confirmed against the catalog: `MOP_grids` contains zero files
matching `hindcast`, only `nowcast`, `forecast`, `seaswellnc` and `seaswellfc`.
Upstream, the window is therefore rolling: six hourly nowcast steps
(`D_0.001_nowcast.nc` has `waveTime = 6`, checked 2026-11-25), then the
forecast to about four days ahead. Nothing older is kept on the server.

**So the site keeps its own 48-hour archive.** Each scheduled run folds its six
nowcast hours into `data/past/<id>.bin.gz` (`update_past` in `build_data.py`)
and drops what is older than 48 h behind the live window. The archive lives in
its own Actions cache, never in git, and the page fetches it only when a point
is pinned or the past button is pressed. Four things about it are not obvious:

- **It keeps its own mask.** The live payload's wet mask is an AND over every
  frame, forecast included, and it moves by a few dozen cells between runs
  (135,907, 135,923 and 135,927 wet cells in three San Diego builds). Keyed to
  that mask the archive would reset at nearly every run. Instead it stores the
  union of cells that have had a nowcast value, grows it as needed, and marks a
  cell with no value in a given hour by `tp = 0`. Only a change of grid shape or
  quantization restarts it.
- **A refused run is a gap, not an interpolation.** Its six hours are simply
  absent. The page draws nothing across a step longer than an hour inside the
  archive, the readout says so, and the Hs trace breaks there. The forecast's
  own 6-hourly steps are still interpolated as before.
- **It starts empty.** It fills six hours per successful run, so a full 48 h
  needs eight consecutive good runs after the first deploy, and any lost cache
  starts it again.
- **The six-hourly schedule alone is not enough.** GitHub fired it about twice
  a day from 2026-11-25 to 2026-12-01, with runs 12 to 18 h apart, and every
  hour that rolls out of CDIP's window between runs is lost. So
  `.github/workflows/archive-past.yml` runs `build_data.py --past-only` every
  hour. It asks CDIP about a grid only when that grid's newest archived hour is
  more than 4 h old, waits 2 h before asking again after finding nothing new,
  and requests only the hours the archive lacks, so each hour is read once.
  When the full refresh runs on time, the hourly job makes no request at all.
  It never deploys; the next refresh ships what it collected. Grids do not all
  share one nowcast clock: on 2026-12-01 the statewide, Ventura, Los Angeles,
  Orange and San Diego grids ended at 18:00 UTC and the other eleven at 17:00.
- **The hourly schedule is unreliable too.** In its first 20 h the hourly job
  fired once on schedule (15:47 UTC on 2026-12-02). So a launchd agent on the
  maintainer's laptop, `ops/trigger_runs.sh`, starts the workflows with
  `gh workflow run` at :17 each hour: the full refresh at 00, 06, 12 and 18 UTC
  and the archive job otherwise. It skips a workflow whose last non-push run
  started within 4 h (refresh) or 40 min (archive), so it never doubles a CDIP
  sweep. GitHub's own schedules stay as a backup. While the laptop sleeps
  nothing is started, and launchd fires once on wake; a sleep longer than 6 h
  leaves a gap. Install: copy the script to
  `~/Library/Application Support/california-swell/` (launchd cannot read
  `~/Documents`), copy `ops/com.california-swell.trigger.plist` to
  `~/Library/LaunchAgents/`, then
  `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.california-swell.trigger.plist`.
  It logs one line per run to `~/Library/Logs/california-swell-trigger.log`,
  trimmed to 500 lines.

Sizes, measured on San Diego: 0.41 MB for six frames, so about 3.7 MB for the
full 54 frames (48 h behind plus the current six), roughly 30 MB across all
sixteen grids. The coastal sea/swell split needs no archive: the alongshore
forecast file already starts about 78 h back, so `build_hindcast.py live` now
reads 48 h behind instead of 6.

`build/test_denial.py` pins the archive (hours kept in place, trimmed to the
window, gaps left as gaps, a moving mask, a grid change) and the hourly pass
(fills the hours between runs without re-reading any, asks nothing when
current, backs off when nothing is new, stops when refused). On real data the
hourly pass and a full build wrote identical bytes for all six shared San Diego
hours over 135,981 cells. Separately,
`build/test_page.mjs` pins how the page re-indexes it onto the live mask. Each
check was seen to fail against a deliberately broken copy of the code.

The historical record exists only as the **1-D alongshore MOP stations**:
**11,594 sites covering all 15 California coastal counties** at ~115 m spacing.

**"Nowcast" means two different things on this server, and conflating them will
bite.** For the *grids* it is a 6-hour buffer. For the *alongshore* stations it
is a rolling multi-year archive that begins exactly where the hindcast stops:

| file | steps | span |
|---|---:|---|
| `_hindcast` | 221,328 | 2000-01-01 → 2025-03-31 23:00 |
| `_nowcast` | 11,663 | 2025-04-01 00:00 → present |
| `_forecast` | 80 | present − 3 d → present + 6 d |

So hindcast + nowcast is a **continuous hourly record from 2000 to now, ~26.6
years, with no gap** — the handoff is seamless at 2025-04-01, which is the
switchover hardcoded in `read_MOPline2.m` (a private MATLAB reader for these files). Use that routine's routing
logic as the reference implementation; a build script should reproduce it rather
than reinvent it.

### Every-site hindcast views (`build_hindcast.py event-full`, `index.html`)

The live page's source menu also opens any of the 20 events, and any year, in
the live style: the same Height/Period/Direction coloring and palettes, county
zoom, pinned readout with an Hs trace, and the sea/swell split. What it cannot
do is fill the water. There is no gridded hindcast, so each alongshore site
emits its own ray along its peak direction, and the space between the coast
and the model edge stays dark. Colors use the station file's own `waveHs`,
`waveTp` and `waveDp`, the quantities the live grids carry, so the two modes
are colored by the same things.

```bash
python build/build_hindcast.py event-full                    # all events, every site
python build/build_hindcast.py event-full --slug 2015-12-11 --regions D   # one county, to check
python build/build_hindcast.py years-full --years 2000-2026  # daily, statewide, every 8th site
python build/build_hindcast.py full-index                    # rebuild the menu from what is on disk
```

One event is one gather over all 11,594 sites (a 7-day hourly window), cut
into a statewide file at every fourth site and one file per county at every
site. Measured on San Diego for 2015-12-11: 1,210 sites in 206 s at 8 workers,
0.62 MB gz. Scaled to the whole coast that is roughly 35 min and 7 MB per
event, or about 12 h and 150 MB for all 20. Restartable: a county already on
disk is skipped.

Checked on that San Diego build: payload Hs/Tp/Dp at D0586 match a direct
read of the station file to within one quantization step at three hours;
swell and sea Hs agree with the July statewide event file (built by the older
`pack()`) to 0.041 m across 303 shared sites, inside two half-steps (0.044 m);
and swell plus sea energy over total energy has median 0.993 (1st and 99th
percentiles 0.95 and 1.03), consistent with the unassigned 0.0813–0.09 Hz gap.

**Storage.** These files are deliberately not in git (`data/history/full/` is
ignored). They are published once as a release asset and unpacked by the
workflow at deploy time:

```bash
# --no-xattrs: macOS tar otherwise packs Finder attributes that GNU tar warns about
tar --no-xattrs -czf hindcast-full.tar.gz -C data/history full
gh release create hindcast-full hindcast-full.tar.gz \
    --title "Every-site hindcast views" --notes "Unpacked into data/history/full at deploy."
# later rebuilds replace the asset in place:
gh release upload hindcast-full hindcast-full.tar.gz --clobber
```

Without the release the page deploys with live data only and the source menu
offers nothing else; the workflow summary says which happened.

### Hindcast product — `build/build_hindcast.py`, `history.html`

```bash
python build/build_hindcast.py sites                          # one HTTP request
python build/build_hindcast.py overview --years 2000-2026 --stride 8
python build/build_hindcast.py events --top 20                # derived, not remembered
python build/build_hindcast.py event --slug 2023-01-06 --stride 4
python build/build_hindcast.py live --stride 4                # coastal sea/swell split
python build/build_hindcast.py live --stride 4 --workers 16   # faster, ruder
```

Overview years are skipped if already built, so a long run can just be
restarted. `--workers` (default 8, or `CDIP_WORKERS`) sets how many sites are
read at once. It used to be 32, which put a few hundred OPeNDAP requests a
second onto a shared academic server four times a day. Whether that rate is what
CDIP's filter objected to is unconfirmed, so the cut is a precaution rather than
a known cure, but it costs almost nothing: measured in CI on the live split, 32
readers took 65 s for 2899 sites and 8 took 77 s. Most of that concurrency was
queueing at the far end, not moving data. Raise it for a one-off local run if
you need to, not on a schedule. Two traps worth knowing about, both of which produced plausible-
looking wrong output before being caught:

- **Site IDs are five characters, so padding depends on the prefix length** —
  `D0586` but `OC001`. The R catalog writes them all four-wide. Getting this
  wrong silently drops every two-letter region, which is 6,358 of 11,594 sites,
  and the result still renders as a perfectly convincing coastline. `gather()`
  now raises if more than 5% of sites return nothing.
- **No fixed Hs ceiling survived the record, so the scale is derived.** An 8 m
  ceiling clipped the January 2023 event; 12 m still clipped 2015-12-11, where
  Humboldt sites reach 13.99 m hourly. Both were set from a handful of sampled
  sites, which says nothing about the extremes across 11,594 of them over 26
  years — and a clipped value still renders as a believable strand. `pack()`
  now measures each payload's own peak and sets `hsMax = ceil(peak × 1.02)`,
  shipped in the metadata the page reads. Across the built set that lands
  between 6.5 m and 15.5 m, with zero saturated samples. The assert remains as
  a backstop against a bug in the derivation itself.

- **The overview is a snapshot, not a daily summary.** Years sample every 24th
  hourly step, so each frame is 00:00 UTC — not a mean, not a maximum. The
  December 2015 event reads 13.56 m in the yearly view against 14.77 m in the
  hourly event view. This also means event *ranking* runs on attenuated peaks,
  so the shortlist is defensible but not a definitive ordering.

- **`gather()` takes a strict time intersection, so one bad site drops a step
  for everyone.** 2017 and 2018 each come out at 364 daily steps instead of 365
  (missing 2017-09-01 and 2018-01-21) because one or two sites of 1,450 lack
  that hour. Timestamps are read per frame from `meta.times`, so labels stay
  correct and the only effect is a one-day skip in 365. Left as is; relaxing the
  intersection would mean per-site time indices for a 0.3% gain.

- **Sea-band coverage is not uniform across the record.** MOP's band estimates
  depend on which offshore buoys were feeding the model (`waveModelInputSource`),
  and that changed: Del Norte has no sea-band estimate until 2005-10, Humboldt
  carries one in ~84% of months, Santa Barbara 100%. Gaps arrive as exactly zero
  energy, indistinguishable from flat calm once drawn, so the page computes and
  reports per-frame coverage and leaves missing sites blank. Worth knowing for
  any analysis using early-record northern sea bands.

`netCDF4`'s OPeNDAP backend is not thread-safe; concurrent opens fail with
"a libcurl function was given a bad argument". The fetch uses processes.

### Design notes

Two tiers, both driven by the alongshore stations:

- **Events** — hourly, all 11,594 sites, full spectra, ~7-day windows around
  named swells. Measured: 0.74 s per site, so ~9 min at 16× concurrency.
- **Overview** — daily samples across the whole 2000→now record via strided
  OPeNDAP (`[::24]`), bulk variables only. Measured: ~1 min for 1,449 sites
  (every 8th, ~1 km spacing). Ship one year per file, lazily loaded.

**Direction should come from the band-split energy flux, not from `Dm`.**
Following `estimateEnergyFlux` in `read_MOPline2.m` — flux is
`ρg·Cg·a1·E` and `ρg·Cg·b1·E` summed over a band — with that file's canonical
bands (swell 0.02–0.0813 Hz, sea 0.09–0.400 Hz). Reproducing the total-band
flux direction matches the file's own `waveDm` to a 1.80° mean offset with 1.38°
residual, which confirms the quantity is right.

Measured over 1,200 hours at D0586: `Dp` jumps >30° in 0.83% of hours, while
`Dm` and both flux directions never do — so `Dm` alone would fix the
discontinuity. But sea and swell each carry 30–70% of the flux for **796 of
those 1,200 hours (66%)**, and their flux directions differ by **22° on average,
up to 39°**. For two-thirds of the record a single mean direction is therefore
smooth but wrong: it points where neither system is going. The split is not a
refinement, it is the signal — and it comes almost free, since the two band sums
share one fetch. Flux magnitude per band gives each layer a natural weight.

Crucially the alongshore files carry far more than the grids do: `waveDm`
(energy-weighted mean direction), `waveEnergyDensity` and `waveMeanDirection`
over 20 frequency bands, the `waveA1/B1/A2/B2` directional moments, and
`waveSxx`/`waveSxy`. The grids carry only bulk `Hs/Tp/Ta/Dp`. **A hindcast
product is therefore better conditioned than the live one**: mean direction is
continuous, so the bimodal-front problem that forces the coherence fade here
disappears by construction, and the per-frequency spectra allow sea and swell to
be split into two independent layers of fur.

**Coastline vs. model-domain edge is separated by depth, not by a flood fill.**
The MOP domains are staircases of nested boxes, and at every step corner the
offshore padding abuts the continent directly, so a fill seeded from either edge
leaks into the other region — an early version marked 83% of the statewide grid
as "land". A mask boundary in shallow water is coast; in deep water it is the
edge of the model. That also gives the distance ramp used to dissolve the fur at
the domain edge instead of cutting it off along a visible staircase.

There are 15 further county-level grids on THREDDS (`B`, `L`, `VE`, `OC`, `SL`,
`SF`, `MA`, `MO`, `SC`, `HU`, `DN`, …), so the zoom-to-detail architecture
extends to the whole coast without changing the renderer.

`R_CA_coefficients` holds the MOP transfer operator itself — one file per site
(the same 11,594), giving `swl_et/ec/es/ec2/es2` over 10 swell bands × 72
directions plus 17 sea bands, along with each site's `shoreNormal`, `depth` and
a `shoreFlag` marking which sites sit on planar natural coastline. That is the
linear map from an offshore directional spectrum to a local one, so a hindcast
can in principle be *recomputed* for any hour with an offshore spectrum rather
than only read back. It does not, however, yield a gridded field: the
coefficients exist at those same coastal sites, not on a 2-D mesh.

## What it is not

Strands are rays, not water-particle trajectories and not orbital motion —
nothing here advects a physical parcel. It traces an already-computed Dp field
rather than integrating the eikonal equation, so caustics are implied, not
resolved. Strand pacing is scaled for legibility, not real time. Color ranges
are percentile-clipped per build, so a calm summer day and a winter event are
not on a common scale.

## Implementation

Plain ES2020, no dependencies, no build step for the front end. Four stacked
canvases (bathymetry wash, animated fur, coastline, pointer UI). Strand count is
steered by an adaptive controller targeting ~50 fps, since per-strand cost
varies by an order of magnitude across machines. Segments are batched into 32
color buckets by a counting sort into preallocated buffers, so a frame costs 32
canvas strokes regardless of strand count.
