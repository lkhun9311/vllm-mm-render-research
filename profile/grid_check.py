"""Check that the size-only stub gives the same image_grid_thw as the real HF image processor.

Sizes are random, plus edge cases near min_pixels, max_pixels and the aspect ratio limit.
Errors count as equal when both sides raise the same exception type and message.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).parent / "hooks"))
from size_only import size_only_grid  # noqa: E402


def stub_grid(ip, height: int, width: int, mutate: bool = False) -> list[int]:
    # The rule the render-server stub uses (hooks/size_only.py), fed the processor's settings.
    size = ip.size
    get = size.get if isinstance(size, dict) else (lambda k: getattr(size, k, None))
    # --mutate drops merge_size from the factor, to show the check can fail.
    merge = 1 if mutate else ip.merge_size
    return size_only_grid(height, width, ip.patch_size, merge, get("shortest_edge"), get("longest_edge"))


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
    parser.add_argument("--revision", default=None, help="Hub revision of the model's processor files")
    args = parser.parse_args()

    torch.set_num_threads(2)
    ip = AutoProcessor.from_pretrained(args.model, revision=args.revision).image_processor
    rng = random.Random(0)
    sizes = [(rng.randint(1, 2500), rng.randint(1, 2500)) for _ in range(args.n)]
    sizes += [(1, 1), (14, 14), (16, 16), (28, 28), (32, 32), (4000, 40), (40, 4000),
              (8000, 39), (39, 8000), (4032, 3024), (8192, 8192)]

    mismatches, errors_equal, error_sizes = [], 0, []
    for height, width in sizes:
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        real = outcome(lambda a=arr: ip(images=[Image.fromarray(a)], return_tensors="pt")["image_grid_thw"][0].tolist())
        stub = outcome(lambda h=height, w=width: stub_grid(ip, h, w, args.mutate))
        if real != stub:
            mismatches.append({"size": [height, width], "real": real, "stub": stub})
        elif real[0] == "err":
            errors_equal += 1
            error_sizes.append([height, width])

    result = {
        "model": args.model,
        "sizes": len(sizes),
        "mismatches": mismatches,
        "same_error": errors_equal,
        "error_sizes": error_sizes,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in result.items()}))
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
