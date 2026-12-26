#!/usr/bin/env python3
"""Recompute dataset counts and synchronisation figures of the SurgSync release.

check_sync.py <release dir>
Reads every timestamp.parquet and episode_meta.json; uses no code of the package.
Prints each criterion with PASS or FAIL; the exit code is 1 if one fails.
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

CARD = {"episodes": 205, "frames": 168132, "online": 109, "offline": 96}
PAPER = {"online": (6.36, 4.72, 5.58, 4.04, 1.69), "offline": (1.35, 0.81, 1.33, 10.0, 0.0)}


def load(path):
    meta = json.load(open(os.path.join(path, "episode_meta.json")))
    stat = json.load(open(os.path.join(path, "time_sync_stat.json")))["per_topic"]
    table = pq.read_table(os.path.join(path, "timestamp.parquet"))
    deltas = {}
    for name in table.column_names:
        if name.startswith("delta_to_master."):
            col = table.column(name).drop_null().to_numpy() / 1e6
            deltas[name[len("delta_to_master."):-3]] = np.abs(col)
    clock = table.column("master_timestamp_ns").to_numpy() / 1e6
    worst = 0.0
    for topic, val in deltas.items():
        ship = stat[topic]
        if ship["n_present"] != len(val):
            worst = np.inf
        elif len(val):
            worst = max(worst, abs(val.mean() - ship["mean_delta_ms"]),
                        abs(np.median(val) - ship["median_delta_ms"]),
                        abs(val.max() - ship["max_delta_ms"]))
    return {"path": path, "meta": meta, "d": deltas, "dt": np.diff(clock), "n": len(clock), "stat_err": worst}


def pooled(eps, images=True):
    return np.concatenate([v for e in eps for k, v in e["d"].items()
                           if images or not k.startswith("image")])


def describe(values):
    return (f"mean {values.mean():.3f} std {values.std():.3f} median {np.median(values):.3f} "
            f"p99 {np.percentile(values, 99):.2f} max {values.max():.1f} n {len(values)}")


def draws(eps, images, count=10000):
    """Mean and median |delta| and mean rate of random groups of four episodes."""
    rng = np.random.default_rng(0)
    vals = [pooled([e], images) for e in eps]
    grid = np.concatenate([np.arange(0, 60, 0.02), [1e9]])
    hist = np.array([np.histogram(np.minimum(v, 1e8), grid)[0] for v in vals])
    sums, nums = np.array([v.sum() for v in vals]), np.array([len(v) for v in vals])
    rate = [1000 / e["dt"] for e in eps]
    rsum, rnum = np.array([r.sum() for r in rate]), np.array([len(r) for r in rate])
    out = []
    for _ in range(count):
        i = rng.choice(len(eps), 4, replace=False)
        cum = np.cumsum(hist[i].sum(0))
        med = grid[np.searchsorted(cum, cum[-1] / 2)]
        out.append((sums[i].sum() / nums[i].sum(), med, rsum[i].sum() / rnum[i].sum()))
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)


def zero_groups(eps):
    """Episodes where the right image, the side image and all ECM topics have only zero delays."""
    group = {True: [], False: []}
    for e in eps:
        fixed = [v for k, v in e["d"].items() if k.startswith(("image", "ECM")) and len(v)]
        group[all(not v.any() for v in fixed)].append(e)
    for zero, sel in group.items():
        if sel:
            print(f"right/side image and ECM delays {'all 0' if zero else 'not all 0'}: {len(sel)} episodes, "
                  f"{sum(e['n'] for e in sel)} frames, all topics: {describe(pooled(sel))}")


def report(checks):
    for name, good in checks:
        print("[check]", "PASS" if good else "FAIL", name)
    bad = not all(good for _, good in checks)
    print("[check] RESULT:", "FAIL" if bad else "PASS")
    return int(bad)


def main():
    root = sys.argv[1]
    checks = []
    paths = sorted(glob.glob(os.path.join(root, "*_data", "episodes", "*", "*")))
    eps = [load(p) for p in paths]
    print("episodes", len(eps), "frames", sum(e["n"] for e in eps),
          "duration_h", round(sum(e["dt"].sum() for e in eps) / 3.6e6, 3))
    print("meta length equals rows:", all(e["meta"]["length_frames"] == e["n"] for e in eps))
    for key in ("recorder_variant", "task", "operator_skill_level", "case_type"):
        print(key, dict(Counter(e["meta"][key] for e in eps)))
    found = Counter(e["meta"]["recorder_variant"] for e in eps)
    found.update(episodes=len(eps), frames=sum(e["n"] for e in eps))
    checks.append(("counts equal the dataset card", all(found[k] == v for k, v in CARD.items())))
    checks.append(("shipped time_sync_stat.json within 1e-6 ms", max(e["stat_err"] for e in eps) < 1e-6))
    print("largest difference from time_sync_stat.json (ms):", max(e["stat_err"] for e in eps))
    for variant, paper in PAPER.items():
        sel = [e for e in eps if e["meta"]["recorder_variant"] == variant]
        print(f"\n== {variant}: {len(sel)} episodes, {sum(e['n'] for e in sel)} frames; paper mean {paper[0]} "
              f"std {paper[1]} median {paper[2]} rate {paper[3]}+-{paper[4]}")
        print("topics present:", Counter(sum(len(v) > 0 for v in e["d"].values()) for e in sel))
        for images in (True, False):
            tag = "all topics" if images else "kinematic only"
            val = pooled(sel, images)
            low, high = draws(sel, images)
            print(f"{tag}: {describe(val)}")
            print(f"  <=10 ms {100 * np.mean(val <= 10):.3f} %  <=100 ms {100 * np.mean(val <= 100):.3f} %")
            print(f"  95 % of 4-episode draws: mean {low[0]:.2f}..{high[0]:.2f} inside={low[0] <= paper[0] <= high[0]}; "
                  f"median {low[1]:.2f}..{high[1]:.2f} inside={low[1] <= paper[2] <= high[1]}; "
                  f"rate {low[2]:.2f}..{high[2]:.2f} inside={low[2] <= paper[3] <= high[2]}")
            if images:
                checks.append((f"{variant}: paper mean {paper[0]} ms inside the 95 % of 4-episode draws",
                               low[0] <= paper[0] <= high[0]))
                checks.append((f"{variant}: paper median {paper[2]} ms inside the 95 % of 4-episode draws",
                               low[1] <= paper[2] <= high[1]))
            elif variant == "online":
                checks.append(("online: 99 % of the kinematic delays within 10 ms", np.mean(val <= 10) >= 0.99))
        for topic in sel[0]["d"]:
            val = np.concatenate([e["d"][topic] for e in sel])
            print(f"  {topic:24s}", describe(val) if len(val) else "absent")
        zero_groups(sel)
        gap = np.concatenate([e["dt"] for e in sel])
        print("interval ms:", describe(gap), f"within 100+-5 %: {100 * np.mean(abs(gap - 100) <= 5):.3f} %")
        print(f"rate Hz: mean {np.mean(1000 / gap):.3f} std {np.std(1000 / gap):.3f} non-positive gaps {np.sum(gap <= 0)}")
        means = sorted((pooled([e]).mean(), os.path.relpath(e["path"], root)) for e in sel)
        print("episode means, lowest and highest:", [(round(float(m), 2), p) for m, p in means[:2] + means[-4:]])
    print()
    sys.exit(report(checks))


if __name__ == "__main__":
    main()
