"""Summarize the device-normalize arms: server CPU ms and latency per request, median over rounds.

Every arm must have the same rounds, or one arm's median would rest on fewer runs than another's.
"""

import json
import re
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
ARMS = ("off", "on", "stub")
for model in ("qwen25vl", "qwen3vl"):
    found = {arm: sorted(d.glob(f"{model}-{arm}-r*.json")) for arm in ARMS}
    rounds_of = {arm: [re.search(r"-r(\d+)\.json$", p.name).group(1) for p in paths] for arm, paths in found.items()}
    if not found["on"] or len({tuple(r) for r in rounds_of.values()}) != 1:
        sys.exit(f"{model}: arms do not have the same rounds: {rounds_of}")
    data = {}
    for arm in ARMS:
        rounds = [json.load(open(p))["rows"] for p in found[arm]]
        for rows in zip(*rounds, strict=True):
            key = rows[0]["setup"]
            assert all(x["setup"] == key for x in rows)
            data.setdefault(key, {})[arm] = (
                statistics.median(x["server_cpu_ms"] for x in rows),
                statistics.median(x["latency_ms"] for x in rows),
            )
    print(f"## {model} (rounds {', '.join(rounds_of['on'])})")
    print("| setup | CPU off | CPU on (#50411) | CPU stub | on vs off | stub vs on | lat off | lat on | lat stub |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, a in data.items():
        off, on, st = a["off"], a["on"], a["stub"]
        print(f"| {key} | {off[0]:.0f} | {on[0]:.0f} | {st[0]:.0f} | {100 * (1 - on[0] / off[0]):.0f}% | "
              f"{100 * (1 - st[0] / on[0]):.0f}% | {off[1]:.0f} | {on[1]:.0f} | {st[1]:.0f} |")
