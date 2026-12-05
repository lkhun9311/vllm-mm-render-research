"""Record the time spent in the Qwen2-VL HF image processor inside the render server."""

import os
import time

_out = os.environ.get("HF_IMAGE_TIME_FILE")
if _out:
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as _m

    _cls = _m.Qwen2VLImageProcessor
    _orig = _cls.__call__

    def _timed(self, *args, **kwargs):
        start = time.process_time()
        wall = time.perf_counter()
        try:
            return _orig(self, *args, **kwargs)
        finally:
            cpu_ms = (time.process_time() - start) * 1000
            wall_ms = (time.perf_counter() - wall) * 1000
            with open(_out, "a") as f:
                f.write(f"{cpu_ms:.3f} {wall_ms:.3f}\n")

    _cls.__call__ = _timed

if os.environ.get("HF_IMAGE_STUB") == "1":
    # Replace the HF image transform with a size-only stub, an ablation of what a metadata-only render saves.
    # The grid comes from the same smart_resize rule; pixel_values is left uninitialised,
    # so the runner allows the stub only with mm_payload "none" or "metadata".
    import torch
    from PIL import Image
    from size_only import size_only_grid
    from transformers.image_processing_utils import BatchFeature
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as _m2

    _orig_call = _m2.Qwen2VLImageProcessor.__call__

    def _flatten(images):
        if isinstance(images, (list, tuple)):
            out = []
            for item in images:
                out.extend(_flatten(item))
            return out
        return [images]

    def _stub(self, images, *args, **kwargs):
        flat = _flatten(images)
        if not all(isinstance(i, Image.Image) for i in flat):
            # Arrays can be channels-first or channels-last; only PIL sizes are unambiguous.
            return _orig_call(self, images, *args, **kwargs)
        size = kwargs.get("size") or self.size
        get = size.get if isinstance(size, dict) else (lambda k: getattr(size, k, None))
        patch = kwargs.get("patch_size") or self.patch_size
        merge = kwargs.get("merge_size") or self.merge_size
        temporal = kwargs.get("temporal_patch_size") or self.temporal_patch_size
        grids = []
        for image in flat:
            grids.append(size_only_grid(image.height, image.width, patch, merge,
                                        get("shortest_edge"), get("longest_edge")))
        rows = sum(g[1] * g[2] for g in grids)
        return BatchFeature(
            data={
                "pixel_values": torch.empty((rows, 3 * temporal * patch * patch)),
                "image_grid_thw": torch.tensor(grids, dtype=torch.long),
            },
            tensor_type=None,
        )

    _m2.Qwen2VLImageProcessor.__call__ = _stub

_kw_out = os.environ.get("HF_KWARGS_FILE")
if _kw_out:
    # Record which normalize/rescale settings reach the HF image processor.
    # This shows whether vLLM's device-side normalization is active for the run.
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as _m3

    _cls3 = _m3.Qwen2VLImageProcessor
    _inner = _cls3.__call__

    def _logged(self, *args, **kwargs):
        with open(_kw_out, "a") as f:
            f.write(f"do_normalize={kwargs.get('do_normalize', '<unset>')} do_rescale={kwargs.get('do_rescale', '<unset>')}\n")
        return _inner(self, *args, **kwargs)

    _cls3.__call__ = _logged
