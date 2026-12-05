"""The size-only grid rule, shared by the render-server stub and the grid check."""

from transformers.models.qwen2_vl import image_processing_qwen2_vl as _m


def size_only_grid(height: int, width: int, patch: int, merge: int,
                   min_pixels: int | None, max_pixels: int | None) -> list[int]:
    rh, rw = _m.smart_resize(height, width, factor=patch * merge, min_pixels=min_pixels, max_pixels=max_pixels)
    return [1, rh // patch, rw // patch]
