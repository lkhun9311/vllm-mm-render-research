"""Measure a real `vllm launch render` server on CPU with image chat requests.

For each image setup it records client latency and server CPU time per request.
A sitecustomize hook records the time spent inside the HF image processor.
That time is the most a metadata-only render could remove.
"""

import argparse
import base64
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from images import EXT_SETUPS, make_image  # noqa: E402
from profile_render import COUNTS, SIZES  # noqa: E402

HOOKS = Path(__file__).parent / "hooks"


def proc_cpu_ms(pid: int) -> float:
    # utime and stime of the process and its waited-for children, in clock ticks.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    ticks = sum(int(fields[i]) for i in (11, 12, 13, 14))
    return ticks * 1000 / os.sysconf("SC_CLK_TCK")


def tree_cpu_ms(pid: int) -> float:
    total = proc_cpu_ms(pid)
    # Children can be started by any thread, and each thread lists its own.
    for task in Path(f"/proc/{pid}/task").iterdir():
        try:
            children = (task / "children").read_text().split()
        except FileNotFoundError:
            continue
        for child in children:
            total += tree_cpu_ms(int(child))
    return total


def provenance(args) -> dict:
    """What a result file needs to say which code and which limits it measured."""
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev = None
    return {
        "vllm_rev": rev,  # the runner starts vLLM from the current directory
        "cpus": sorted(os.sched_getaffinity(0)),
        "stub": args.stub,
        "server_args": args.server_arg,
    }


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def read_hf_ms(path: Path) -> tuple[float, float]:
    if not path.exists():
        return 0.0, 0.0
    cpu = wall = 0.0
    for line in path.read_text().split("\n"):
        if line:
            c, w = line.split()
            cpu += float(c)
            wall += float(w)
    return cpu, wall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--port", type=int, default=18321)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--modes", default="tensors,none")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--no-hf-time", action="store_true")
    parser.add_argument("--save-responses", default=None)
    parser.add_argument("--suite", choices=["base", "ext"], default="base")
    parser.add_argument("--server-arg", action="append", default=[], help="Extra argument for `vllm launch render`.")
    parser.add_argument("--log-kwargs", default=None, help="File that records do_normalize/do_rescale per HF call.")
    args = parser.parse_args()
    if args.stub and not set(args.modes.split(",")) <= {"none", "metadata"}:
        # The stub returns uninitialised pixel_values, which "tensors" would serialise.
        parser.error("--stub works only with --modes none or metadata")
    if args.stub and not args.no_hf_time:
        # The stub replaces the timing wrapper, so HF time would read zero.
        parser.error("--stub needs --no-hf-time")
    if port_in_use(args.port):
        # Another server would answer /health while CPU is counted for the new one.
        parser.error(f"port {args.port} is already in use")
    # Remove earlier output so a failed rerun cannot leave a previous result in place.
    Path(args.out).unlink(missing_ok=True)
    if args.log_kwargs:
        Path(args.log_kwargs).unlink(missing_ok=True)

    hf_file = Path(args.out).with_suffix(".hftime")
    hf_file.unlink(missing_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{HOOKS}:{env.get('PYTHONPATH', '')}"
    for key in ("HF_IMAGE_TIME_FILE", "HF_IMAGE_STUB", "HF_KWARGS_FILE"):
        # An inherited value would silently change what the run measures.
        env.pop(key, None)
    if not args.no_hf_time:
        env["HF_IMAGE_TIME_FILE"] = str(hf_file)
    if args.stub:
        env["HF_IMAGE_STUB"] = "1"
    if args.log_kwargs:
        env["HF_KWARGS_FILE"] = args.log_kwargs
    if args.save_responses:
        Path(args.save_responses).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "launch", "render",
        args.model, "--port", str(args.port),
        "--limit-mm-per-prompt", json.dumps({"image": max(COUNTS)}),
        *args.server_arg,
    ]
    log = open(Path(args.out).with_suffix(".server.log"), "w")
    server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{args.port}"
    rows = []
    seed = iter(range(10**9))

    def next_seed() -> int:
        return next(seed)

    try:
        client = httpx.Client(timeout=300)
        for _ in range(600):
            if server.poll() is not None:
                raise RuntimeError("render server exited during startup")
            try:
                if client.get(f"{base}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("render server did not become healthy")

        if args.suite == "base":
            setups = [
                (f"{w}x{h}-{c}", [dict(width=w, height=h)] * c)
                for w, h in SIZES
                for c in COUNTS
            ]
        else:
            setups = EXT_SETUPS
        for label, specs in setups:
            for mode in args.modes.split(","):
                # Every request carries new images so the processor cache never hits.
                bodies = []
                for _ in range(args.repeats + 1):
                    content = []
                    for spec in specs:
                        mime, data = make_image(seed=next_seed(), **spec)
                        url = f"data:{mime};base64," + base64.b64encode(data).decode()
                        content.append({"type": "image_url", "image_url": {"url": url}})
                    content.append({"type": "text", "text": "Describe the images."})
                    bodies.append(
                        {
                            "model": args.model,
                            "messages": [{"role": "user", "content": content}],
                            "mm_payload": mode,
                        }
                    )
                # The first request is a warm-up and is not recorded.
                client.post(f"{base}/v1/chat/completions/render", json=bodies[0]).raise_for_status()
                lat, resp_kib = [], []
                # CPU ticks are 10 ms, so CPU time is summed over all timed requests.
                c0 = tree_cpu_ms(server.pid)
                h0 = read_hf_ms(hf_file)
                for body in bodies[1:]:
                    t0 = time.perf_counter()
                    r = client.post(f"{base}/v1/chat/completions/render", json=body)
                    t1 = time.perf_counter()
                    r.raise_for_status()
                    lat.append((t1 - t0) * 1000)
                    resp_kib.append(len(r.content) / 1024)
                    if args.save_responses and not lat[1:]:
                        name = f"{label}-{mode}.json"
                        (Path(args.save_responses) / name).write_bytes(r.content)
                c1 = tree_cpu_ms(server.pid)
                h1 = read_hf_ms(hf_file)
                n = len(bodies) - 1
                row = {
                    "setup": label, "count": len(specs), "mode": mode,
                    "latency_ms": round(statistics.median(lat), 2),
                    "server_cpu_ms": round((c1 - c0) / n, 2),
                    "hf_cpu_ms": round((h1[0] - h0[0]) / n, 2),
                    "hf_wall_ms": round((h1[1] - h0[1]) / n, 2),
                    "response_kib": round(statistics.median(resp_kib), 1),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()

    with open(args.out, "w") as f:
        json.dump({"model": args.model, "repeats": args.repeats, "provenance": provenance(args), "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
