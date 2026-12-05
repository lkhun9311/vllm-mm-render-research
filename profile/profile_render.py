"""Break down where vLLM spends CPU time when it renders an image request.

The question is how much of the render cost goes to pixel transforms
(resize, normalize, patchify) that a metadata-only render does not need.
"""

import argparse
import io
import json
import statistics
import time

import numpy as np
import torch
from PIL import Image
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs

SIZES = [(512, 512), (1280, 720), (1920, 1080), (3024, 4032)]
COUNTS = [1, 4]


def make_jpeg(width: int, height: int, seed: int) -> bytes:
    # A smooth gradient with mild noise compresses like a photo, unlike pure noise.
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 255, width, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 255, height, dtype=np.float32)[:, None, None]
    base = (x + y) / 2 + np.array([0, 40, 80], dtype=np.float32)
    noise = rng.normal(0, 12, size=(height, width, 3)).astype(np.float32)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def decode(jpeg: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(jpeg))
    return img.convert("RGB")


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model_config = ModelConfig(
        args.model,
        seed=0,
        limit_mm_per_prompt={"image": max(COUNTS)},
        mm_processor_cache_gb=0,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    info = processor.info
    tokenizer = info.get_tokenizer()
    image_processor = info.get_hf_processor().image_processor

    rows = []
    for width, height in SIZES:
        for count in COUNTS:
            jpegs = [make_jpeg(width, height, seed=i) for i in range(count)]
            prompt_text = (
                "<|im_start|>user\n"
                + "<|vision_start|><|image_pad|><|vision_end|>" * count
                + "Describe the images.<|im_end|>\n<|im_start|>assistant\n"
            )
            prompt = tokenizer.encode(prompt_text)

            samples: dict[str, list[float]] = {}
            num_tokens_full = None
            num_tokens_meta = None
            # The first iteration is a warm-up and is not recorded.
            for it in range(args.repeats + 1):
                t0 = time.perf_counter()
                images = [decode(j) for j in jpegs]
                t_decode = time.perf_counter() - t0

                t0 = time.perf_counter()
                meta = [
                    info.get_num_image_tokens(
                        image_width=img.width,
                        image_height=img.height,
                        image_processor=image_processor,
                        mm_kwargs={},
                    )
                    for img in images
                ]
                t_meta = time.perf_counter() - t0

                timing = TimingContext(enabled=True)
                inputs = ProcessorInputs(
                    prompt,
                    info.parse_mm_data({"image": images}),
                )
                t0 = time.perf_counter()
                result = processor.apply(inputs, timing)
                t_apply = time.perf_counter() - t0

                image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
                num_tokens_full = result["prompt_token_ids"].count(image_token_id)
                num_tokens_meta = sum(meta)
                if it == 0:
                    continue
                for key, value in timing.stage_secs.items():
                    samples.setdefault(key, []).append(value)
                samples.setdefault("decode", []).append(t_decode)
                samples.setdefault("metadata_only", []).append(t_meta)
                samples.setdefault("apply_total", []).append(t_apply)

            row = {
                "width": width,
                "height": height,
                "count": count,
                "jpeg_kib": round(sum(len(j) for j in jpegs) / 1024, 1),
                "image_tokens_full": num_tokens_full,
                "image_tokens_metadata": num_tokens_meta,
                "ms": {k: round(median(v) * 1000, 3) for k, v in samples.items()},
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    with open(args.out, "w") as f:
        json.dump(
            {
                "model": args.model,
                "threads": args.threads,
                "repeats": args.repeats,
                "torch": torch.__version__,
                "rows": rows,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
