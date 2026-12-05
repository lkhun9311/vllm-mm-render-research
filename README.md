# vllm-mm-render-research

Can vLLM render an image request from metadata alone, skipping the pixel transforms that only the encoder needs, and how much CPU does that save?

Upstream: tracking issue [vllm#56172](https://github.com/vllm-project/vllm/issues/56172), and the change that came out of this work, [vllm#70236](https://github.com/vllm-project/vllm/pull/70236) (open, in review).

## Limits first

- Two model families (Qwen2.5-VL, Qwen3-VL), synthetic images, one CPU host shared with other jobs.
  Most CPU numbers below are from `/proc` ticks over short runs; single rounds swing by up to 2x on small setups.
- The early A/B uses a stub, not the real change: it is an ablation of what skipping the HF transform could save.
- The GPU numbers for the real change come from one g5.2xlarge (A10G) and one model, and are in the PR, not in this repository.
- The real change makes repeated images slower on that GPU run (p50 42-44ms to 48ms, p99 159-166ms to 199-226ms), because metadata-only results skip the processor cache.

## Where it ended up

[vllm#70236](https://github.com/vllm-project/vllm/pull/70236) computes `image_grid_thw` from the image size for Qwen2/2.5/3-VL PIL images when a render request does not need pixel tensors.
On the GPU run in the PR (8 req/s offered, four 1080p images per request, unique images), render API server CPU fell from 1.35 to 0.63 cores, and render went from 5.5 req/s with dropped requests to every offered request.
Prompt and output token ids match main for the render, encode, generate flow on 10 image sets.

## Checks in this repository

`tests/` checks that the size-only grid matches the HF processor's `image_grid_thw` for both models, over random sizes and aspect-ratio edge cases, and that the check fails when the rule is broken on purpose.
It needs no vLLM, only the processor and tokenizer files of the two models from the Hugging Face Hub, at pinned revisions:

```bash
pip install "torch==2.14.0+cpu" torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers==5.23.0 pillow numpy pytest
pytest -q tests
```

The profiling scripts in `profile/` need a vLLM checkout; each script says which environment variables it reads.
Render server logs are not published.

## Day 1 (2026-11-19): where render time goes

Setup: vLLM main b4853f2f49, CPU, 4 threads, Qwen2.5-VL-3B-Instruct processor (transformers 5.23, `Qwen2VLImageProcessor`), synthetic JPEG photos at quality 90, median of 7 runs after one warm-up.
Script: `profile/profile_render.py`. Raw numbers: `results/2026-11-19-qwen25vl-stages.json`.

| Image | Count | Image tokens | Decode ms | Hash ms | HF transform ms | Token count from size ms | HF share of decode + processor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512x512 | 1 | 324 | 0.8 | 0.2 | 1.1 | 0.02 | 48% |
| 512x512 | 4 | 1,296 | 3.2 | 0.8 | 4.3 | 0.07 | 50% |
| 1280x720 | 1 | 1,196 | 2.7 | 0.6 | 3.6 | 0.04 | 51% |
| 1280x720 | 4 | 4,784 | 10.7 | 2.3 | 16.0 | 0.08 | 55% |
| 1920x1080 | 1 | 2,691 | 6.4 | 1.4 | 11.2 | 0.05 | 58% |
| 1920x1080 | 4 | 10,764 | 25.6 | 4.8 | 49.5 | 0.09 | 60% |
| 3024x4032 | 1 | 15,552 | 38.4 | 8.4 | 26.9 | 0.07 | 35% |
| 3024x4032 | 4 | 62,208 | 149.2 | 32.7 | 118.4 | 0.10 | 39% |

- The token count from image size alone (`get_num_image_tokens`) matched the full processor in every case.
- Times are wall-clock with 4 torch threads, not CPU time, and the HF stage is the whole processor call, not only resize/normalize/patchify.
- Correction: the real media loader keeps the original bytes (`MediaWithBytes`), and the hasher hashes those bytes (`vllm/multimodal/hasher.py:118-131`), not decoded pixels. This script passed plain PIL images, so its hash column measures pixel hashing and does not represent the server. Hashing does not force a decode.

## Day 1 (2026-11-19): A/B on a real render server

Setup: `vllm launch render` on CPU (4 cores, 10G cap), chat render requests with base64 JPEGs, `mm_payload: "none"`, default processor cache on.
Each request carries new images, so the processor cache never hits.
Median latency over 7 timed requests after one warm-up; server CPU from `/proc` summed over the 7 requests.
Script: `profile/render_e2e.py`.

- **main**: unmodified.
- **stub**: `profile/hooks/sitecustomize.py` replaces the HF image processor call with a size-only stub that returns the same `image_grid_thw` from `smart_resize` and an uninitialised `pixel_values`.

| Image | Count | Image tokens | Server CPU ms/req, main | Server CPU ms/req, stub | CPU saved | Latency ms, main | Latency ms, stub |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512x512 | 1 | 324 | 31 | 11 | 64% | 11 | 3 |
| 512x512 | 4 | 1,296 | 49 | 24 | 50% | 10 | 9 |
| 1280x720 | 1 | 1,196 | 39 | 27 | 30% | 12 | 11 |
| 1280x720 | 4 | 4,784 | 106 | 43 | 59% | 31 | 15 |
| 1920x1080 | 1 | 2,691 | 54 | 33 | 39% | 24 | 17 |
| 1920x1080 | 4 | 10,764 | 179 | 77 | 57% | 74 | 30 |
| 3024x4032 | 1 | 15,552 | 159 | 111 | 30% | 109 | 79 |
| 3024x4032 | 4 | 62,208 | 679 | 430 | 37% | 311 | 212 |

Equivalence:
- The `none` responses (token ids, offsets, hashes, placeholders) are identical between main and stub for all 8 setups except `request_id` (`results/ab-responses/`).
  The runner saves the first timed response of each setup, not all of them.
- The size-only grid matched the HF `image_grid_thw` in-process; the checked-in run (`results/2026-11-19-grid-*.json`) covers 311 sizes per model, 300 random up to 2500px plus 11 fixed, with the same error on the 5 sizes whose aspect ratio HF rejects.
- `mm_metadata` is null in `none` mode on main, so grids were checked in-process, not through the server.

Reading:
- Removing the HF transform cuts server CPU per request by 30-64% after rounding; two single-image setups are just under 30% before rounding (29.6% and 29.7%).
- The stub is an ablation, not a strict bound in either direction.
  It still allocates `pixel_values`, which vLLM later casts to the model dtype, so a real path could save more.
  It also skips HF option checks, so a real path must keep those and reproduce per-image grids, processor kwargs and model-specific metadata.
- Decoding is still paid. Since hashes use the original bytes, a header-only size read could remove it too, but EXIF orientation and mode conversion need care.
- One model family (Qwen2.5-VL), synthetic JPEGs, one size per request. Mixed sizes, PNG, EXIF rotation and Qwen3-VL are not measured yet.

Rejected measurement: an earlier run timed the HF call with process CPU time inside a hook.
With several images the calls overlap, and the hook counted the same CPU more than once (HF wall time above request latency).
Those numbers are kept in `results/2026-11-19-qwen25vl-render-e2e.json` only for the `tensors` vs `none` response size, which `#65018` already addresses.

## Day 1 (2026-11-19, evening): Qwen3-VL, formats, EXIF, 30 requests per setup

The single-run numbers above swing by up to 2x on small setups, because `/proc` CPU ticks are 10 ms and other jobs share the machine (load 4-9).
This run uses 30 timed requests per setup and two rounds, the second with stub before main.
Same server, cap and script, plus `profile/images.py` for the extra inputs (`--suite ext`).
Raw numbers: `results/ab3/`.
Server CPU ms per request, main -> stub, mean of the two rounds; latency is the mean of the two medians.

| Model | Setup | CPU main -> stub | Saved, round 1 / 2 | Latency ms, main -> stub |
|---|---|---:|---:|---:|
| Qwen2.5-VL-3B | 512x512 x1 | 23 -> 14 | 41% / 42% | 5 -> 4 |
| Qwen2.5-VL-3B | 1920x1080 x1 | 52 -> 30 | 41% / 45% | 24 -> 15 |
| Qwen2.5-VL-3B | 1920x1080 x4 | 195 -> 80 | 63% / 53% | 82 -> 35 |
| Qwen2.5-VL-3B | 3024x4032 x1 | 154 -> 120 | 22% / 22% | 107 -> 87 |
| Qwen2.5-VL-3B | 3024x4032 x4 | 668 -> 450 | 33% / 32% | 302 -> 221 |
| Qwen2.5-VL-3B | 4 mixed sizes | 302 -> 142 | 46% / 58% | 156 -> 92 |
| Qwen2.5-VL-3B | PNG 1920x1080 x1 | 73 -> 50 | 29% / 34% | 50 -> 40 |
| Qwen2.5-VL-3B | EXIF-rotated, 4 mixed | 143 -> 60 | 56% / 60% | 49 -> 28 |
| Qwen3-VL-2B | 512x512 x1 | 17 -> 15 | 2% / 16% | 4 -> 5 |
| Qwen3-VL-2B | 1920x1080 x1 | 52 -> 34 | 36% / 33% | 25 -> 19 |
| Qwen3-VL-2B | 1920x1080 x4 | 209 -> 89 | 47% / 64% | 98 -> 43 |
| Qwen3-VL-2B | 3024x4032 x1 | 218 -> 131 | 38% / 42% | 176 -> 96 |
| Qwen3-VL-2B | 3024x4032 x4 | 916 -> 499 | 44% / 47% | 574 -> 271 |
| Qwen3-VL-2B | 4 mixed sizes | 346 -> 161 | 48% / 58% | 215 -> 111 |
| Qwen3-VL-2B | PNG 1920x1080 x1 | 74 -> 55 | 28% / 24% | 52 -> 43 |
| Qwen3-VL-2B | EXIF-rotated, 4 mixed | 180 -> 67 | 55% / 68% | 80 -> 35 |

All setups, including RGBA PNG, grayscale, WebP, 32x32 and 4000x40, are in `results/ab3/`.

Equivalence (`results/ab2-responses/`, 28 setups over both models):
- The saved `none` response of each setup is identical between main and stub except `request_id`.
- `profile/grid_check.py` compares the size-only grid with HF `image_grid_thw` on 311 sizes per model: 0 mismatches, and the same error on the 5 sizes HF rejects.
  Breaking the rule on purpose (factor `patch` instead of `patch * merge`) makes most sizes mismatch; `tests/` checks this on every CI run.

Reading:
- Requests with four images save 31-73% of server CPU and up to 58% of latency, on both models.
  One exception: Qwen3-VL with four 512x512 images gave 47% and 19% in the two rounds.
- One JPEG of 1280x720 or more mostly saves 22-45%; one grayscale 1280x720 image saved 14% in one round.
- A single 512x512 image saved about 41% on Qwen2.5-VL but 2-16% on Qwen3-VL; the request costs 14-23ms of server CPU either way.
- PNG and WebP save less (16-34% for one 1080p image). A larger decode share would explain it, but decode time was not measured per format.
- Qwen3-VL uses the same `Qwen2VLImageProcessor` with patch 16 and a resize factor of 32 (28 on Qwen2.5-VL); the stub reads both from the processor.

Requirements found by review, not covered by the stub (checked against the HF source):
- `do_resize=False` skips `smart_resize` in HF; the stub always resizes, so grids differ.
- Request-level `min_pixels`/`max_pixels` override `size` in HF; the stub reads `size` only.
- A real path must keep hashing on the original bytes, and the rules for UUIDs, processor kwargs and media kwargs.

## Day 4 (2026-11-22): against device-side normalize (#50411)

vLLM can move normalize to the device (`--mm-device-do-normalize`, on by default after #50411).
The question was whether that already takes most of the saving, leaving little for a metadata-only render.
Script: `profile/ab_device_normalize.sh`, three arms (normalize off, on, size-only stub), 7 requests per setup.
It was run twice (`FIRST_ROUND=1`, then `FIRST_ROUND=3`), each time two rounds in opposite order, so the table is the median of four rounds.
With rounds 1 and 2 only, the Qwen2.5-VL 1920x1080 x4 row reads 323 -> 168 -> 86.
Summary: `results/2026-11-22-device-normalize/SUMMARY.md`, rebuilt from the raw files by `profile/summarize_arms.py`.

| Model | Setup | CPU ms off -> on -> stub | Stub saves over on |
|---|---|---:|---:|
| Qwen2.5-VL-3B | 1920x1080 x4 | 277 -> 166 -> 81 | 51% |
| Qwen2.5-VL-3B | 3024x4032 x4 | 1523 -> 741 -> 451 | 39% |
| Qwen3-VL-2B | 1920x1080 x4 | 306 -> 139 -> 87 | 37% |
| Qwen3-VL-2B | 3024x4032 x4 | 1737 -> 858 -> 494 | 42% |

Device normalize removes about half of the CPU on large images, and skipping the transform still saves 30-61% of what is left on four-image requests.
Single small images stay within the noise.
With normalize off, HF can keep pixels as uint8 while the stub allocates float pixels, so the stub column also differs in allocation and casting cost.
Qwen3-VL with four 512x512 images used more CPU with device normalize on (49ms against 41ms).

