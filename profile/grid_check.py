"""Check that the size-only stub gives the same image_grid_thw as the real HF image processor.

Sizes are random, plus edge cases near min_pixels, max_pixels and the aspect ratio limit.
Errors count as equal when both sides raise the same exception type and message.
"""

import argparse
import json
import random
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor


def stub_grid(ip, height: int, width: int, mutate: bool = False) -> list[int]:
    # Same rule as profile/hooks/sitecustomize.py.
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as m

    size = ip.size
    get = size.get if isinstance(size, dict) else (lambda k: getattr(size, k, None))
    # --mutate drops merge_size from the factor, to show the check can fail.
    factor = ip.patch_size if mutate else ip.patch_size * ip.merge_size
    rh, rw = m.smart_resize(
        height,
        width,
        factor=factor,
        min_pixels=get("shortest_edge"),
        max_pixels=get("longest_edge"),
    )
    return [1, rh // ip.patch_size, rw // ip.patch_size]


def outcome(fn):
    try:
        return ("ok", fn())
    except Exception as e:  # noqa: BLE001
        return ("err", f"{type(e).__name__}: {e}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mutate", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    ip = AutoProcessor.from_pretrained(args.model).image_processor
    rng = random.Random(0)
    sizes = [(rng.randint(1, 2500), rng.randint(1, 2500)) for _ in range(args.n)]
    sizes += [(1, 1), (14, 14), (16, 16), (28, 28), (32, 32), (4000, 40), (40, 4000),
              (8000, 39), (39, 8000), (4032, 3024), (8192, 8192)]

    mismatches, errors_equal = [], 0
    for height, width in sizes:
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        real = outcome(lambda a=arr: ip(images=[Image.fromarray(a)], return_tensors="pt")["image_grid_thw"][0].tolist())
        stub = outcome(lambda h=height, w=width: stub_grid(ip, h, w, args.mutate))
        if real != stub:
            mismatches.append({"size": [height, width], "real": real, "stub": stub})
        elif real[0] == "err":
            errors_equal += 1

    result = {
        "model": args.model,
        "sizes": len(sizes),
        "mismatches": mismatches,
        "same_error": errors_equal,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: (len(v) if k == "mismatches" else v) for k, v in result.items()}))
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
