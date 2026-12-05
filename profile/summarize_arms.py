"""Summarize the device-normalize arms: server CPU ms and latency per request, median over rounds."""

import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
for model in ("qwen25vl", "qwen3vl"):
    data = {}
    for arm in ("off", "on", "stub"):
        rounds = [json.load(open(p))["rows"] for p in sorted(d.glob(f"{model}-{arm}-r*.json"))]
        for rows in zip(*rounds, strict=True):
            key = rows[0]["setup"]
            assert all(x["setup"] == key for x in rows)
            data.setdefault(key, {})[arm] = (
                statistics.median(x["server_cpu_ms"] for x in rows),
                statistics.median(x["latency_ms"] for x in rows),
            )
    print(f"## {model}")
    print("| setup | CPU off | CPU on (#50411) | CPU stub | on vs off | stub vs on | lat off | lat on | lat stub |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, a in data.items():
        off, on, st = a["off"], a["on"], a["stub"]
        print(f"| {key} | {off[0]:.0f} | {on[0]:.0f} | {st[0]:.0f} | {100 * (1 - on[0] / off[0]):.0f}% | "
              f"{100 * (1 - st[0] / on[0]):.0f}% | {off[1]:.0f} | {on[1]:.0f} | {st[1]:.0f} |")
