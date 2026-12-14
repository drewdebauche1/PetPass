"""Turn the door's own log into test numbers for the report. Runs on the Pi; sends nothing anywhere.

    python3 analyze_log.py --since "2026-12-14 13:00"            # reads journalctl itself
    python3 analyze_log.py --file door-log.txt                    # or a saved log

Prints a summary and writes trials.csv (one row per unlock), ready to paste into the trial log.

For every unlock it measures:
  first_seen_to_unlock_s   first camera motion on that side -> latch released (approach time, TC4)
  unlock_to_passage_s      latch released -> pet breaks a beam
  passage_s                first beam -> both beams clear (crossing time)
  clear_to_locked_s        both beams clear -> latch engaged again
It also counts recognitions per label (TC2/TC3), crossing results (TC6), faults (TC10),
remote unlocks (TC8), kept-indoors blocks and stray warnings (TC5/TC3), and the model's
time per frame (TC4).
"""
import argparse
import csv
import re
import statistics
import subprocess
from collections import Counter
from datetime import datetime

LINE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) (\w+) ([\w.]+): (.*)")
APPROACH_GAP_S = 3.0   # motion on a side after a quiet gap this long starts a new approach


def parse(lines):
    for raw in lines:
        m = LINE.search(raw)
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
            yield t, m.group(3), m.group(4)


def stats(values, unit="s", nd=2):
    if not values:
        return "no data"
    v = sorted(values)
    p95 = v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]
    return (f"n={len(v)}, median {round(statistics.median(v), nd)} {unit}, "
            f"p95 {round(p95, nd)} {unit}, max {round(v[-1], nd)} {unit}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help='journalctl --since value, e.g. "2026-12-14 13:00" or "1 hour ago"')
    ap.add_argument("--until", help="journalctl --until value")
    ap.add_argument("--file", help="read a saved log instead of journalctl")
    ap.add_argument("--csv", default="trials.csv")
    args = ap.parse_args()

    if args.file:
        lines = open(args.file, errors="replace").read().splitlines()
    else:
        cmd = ["journalctl", "-u", "petpass-door", "--no-pager", "-o", "short"]
        if args.since: cmd += ["--since", args.since]
        if args.until: cmd += ["--until", args.until]
        lines = subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()

    recog, recog_ms, crossings, faults = Counter(), [], Counter(), Counter()
    remote, blocked, strays, granted_conf = 0, Counter(), Counter(), []
    last_motion = {}            # side -> (start of current approach, last motion time)
    trials, cur = [], None
    pending_remote = False

    for t, name, msg in parse(lines):
        m = re.match(r"Approach on (\w+) side", msg)
        if m:
            side = m.group(1)
            start, last = last_motion.get(side, (None, None))
            if last is None or (t - last).total_seconds() > APPROACH_GAP_S:
                start = t
            last_motion[side] = (start, t)
            continue
        m = re.match(r"Recognition: (\S+) \((?:confidence=([\d.]+)|reason=(\w+)), took (\d+) ms\)", msg)
        if m:
            recog[m.group(1)] += 1
            recog_ms.append(int(m.group(4)))
            if m.group(2):
                granted_conf.append(float(m.group(2)))
                # which side: the most recent motion
                side = max(last_motion, key=lambda s: last_motion[s][1]) if last_motion else "?"
                cur = {"time": t.strftime("%H:%M:%S"), "trigger": f"pet:{m.group(1)}",
                       "confidence": m.group(2), "side": side,
                       "first_seen": last_motion.get(side, (t, t))[0], "recognized": t}
            continue
        if "Test unlock armed" in msg:
            remote += 1
            pending_remote = True
            continue
        if msg.startswith("LOCKED -> UNLOCKED"):
            if cur is None or pending_remote:
                cur = {"time": t.strftime("%H:%M:%S"), "trigger": "remote unlock" if pending_remote else "?",
                       "confidence": "", "side": "", "first_seen": None, "recognized": None}
            pending_remote = False
            cur["unlocked"] = t
            continue
        if msg.startswith("UNLOCKED -> PASSAGE") and cur:
            cur["passage"] = t
            continue
        m = re.match(r"PASSAGE -> WAIT_CLOSE \((\w+)\)", msg)
        if m:
            crossings[m.group(1)] += 1
            if cur:
                cur["result"], cur["clear"] = m.group(1), t
            continue
        if "UNLOCKED -> WAIT_CLOSE" in msg:
            crossings["no passage (10 s timeout)"] += 1
            if cur:
                cur["result"], cur["clear"] = "no_passage", t
            continue
        if msg.startswith("WAIT_CLOSE -> LOCKED") and cur:
            cur["locked"] = t
            trials.append(cur)
            cur = None
            continue
        m = re.match(r"-> FAULT \((\w+)\)", msg)
        if m:
            faults[m.group(1)] += 1
            continue
        m = re.match(r"kept indoors: door stays locked for (\S+)", msg)
        if m:
            blocked[m.group(1)] += 1
            continue
        m = re.search(r"cloud event \w+ \(stray", msg)
        if m:
            strays["stray warning sent"] += 1

    def dt(a, b):
        return round((b - a).total_seconds(), 2) if a and b else ""

    rows = []
    for tr in trials:
        rows.append({
            "time": tr["time"], "trigger": tr["trigger"], "confidence": tr["confidence"], "side": tr["side"],
            "first_seen_to_unlock_s": dt(tr.get("first_seen"), tr.get("unlocked")),
            "unlock_to_passage_s": dt(tr.get("unlocked"), tr.get("passage")),
            "passage_s": dt(tr.get("passage"), tr.get("clear")) if tr.get("passage") else "",
            "clear_to_locked_s": dt(tr.get("clear"), tr.get("locked")),
            "result": tr.get("result", ""),
        })
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["time"])
        w.writeheader()
        w.writerows(rows)

    num = lambda key: [r[key] for r in rows if isinstance(r[key], float)]
    pets = [r for r in rows if r["trigger"].startswith("pet:")]
    print("=== PetPass log summary ===")
    print(f"Unlocks: {len(rows)} ({len(pets)} by recognition, {sum(r['trigger'] == 'remote unlock' for r in rows)} remote)")
    print("Recognitions by label:", dict(recog.most_common()))
    print("Model time per frame (TC4):", stats(recog_ms, "ms", 0))
    print("Confidence of granted recognitions:", stats(granted_conf, "", 3))
    print("First motion -> latch released (TC4):", stats([r["first_seen_to_unlock_s"] for r in pets if isinstance(r["first_seen_to_unlock_s"], float)]))
    print("Latch released -> pet in doorway:", stats(num("unlock_to_passage_s")))
    print("Crossing time (first beam -> beams clear):", stats(num("passage_s")))
    print("Beams clear -> latch engaged:", stats(num("clear_to_locked_s")))
    print("Crossing results (TC6):", dict(crossings))
    print("Faults (TC10):", dict(faults) or "none")
    print("Kept-indoors blocks (TC5):", dict(blocked) or "none")
    print("Stray warnings sent:", strays.get("stray warning sent", 0))
    print(f"Per-unlock details written to {args.csv}")


if __name__ == "__main__":
    main()
