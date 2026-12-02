#!/bin/bash
# Start the CDIP workflows from this laptop, because GitHub's own schedules
# fire late or not at all (none at all from 2026-12-01 02:07 UTC for 24 h).
# launchd runs an installed copy hourly at :17 (ops/com.california-swell.trigger.plist;
# install steps in README, "The hourly schedule is unreliable too")
#
# Every sixth UTC hour (00, 06, 12, 18) it starts the full refresh, otherwise
# the cheap past-only archive job. Each is skipped when a run of the same
# workflow already started recently (GitHub's schedule, a manual run), so the
# laptop never doubles a 1.1 GB CDIP sweep. Push deploys don't count: they
# reuse cached payloads and ask CDIP nothing.
#
# After sleep, launchd fires once for the missed slots. CDIP keeps 6 h of
# nowcast, so a laptop asleep longer than that leaves a gap in the archive.
# Disk: this script plus a log trimmed to 500 lines.

REPO=holdenlesliebole/california-swell
GH=/opt/homebrew/bin/gh
LOG="$HOME/Library/Logs/california-swell-trigger.log"

say() { echo "$(date -u +%Y-%m-%dT%H:%MZ) $*" >> "$LOG"; }

# minutes since the newest non-push run of a workflow started (9999 if none)
age_min() {
  "$GH" run list -R "$REPO" --workflow "$1" --limit 10 \
    --json event,createdAt -q '[.[] | select(.event != "push")][0].createdAt // ""' 2>/dev/null |
  python3 -c '
import sys, datetime as d
s = sys.stdin.read().strip()
if not s: print(9999)
else:
    t = d.datetime.fromisoformat(s.replace("Z", "+00:00"))
    print(int((d.datetime.now(d.timezone.utc) - t).total_seconds() // 60))'
}

hour=$((10#$(date -u +%H)))
if (( hour % 6 == 0 )); then wf=refresh-swell.yml; fresh=240; else wf=archive-past.yml; fresh=40; fi

age=$(age_min "$wf")
if [[ -z "$age" ]]; then
  say "$wf: could not reach GitHub, skipped"
elif (( age < fresh )); then
  say "$wf: a run started $age min ago, skipped"
elif "$GH" workflow run "$wf" -R "$REPO" >/dev/null 2>&1; then
  say "$wf: started (previous run $age min ago)"
else
  say "$wf: start request failed"
fi

tail -n 500 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
