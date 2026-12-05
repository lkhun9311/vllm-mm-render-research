"""Synthetic test images in several formats, modes and EXIF orientations."""

import io

import numpy as np
from PIL import Image


def _pixels(width: int, height: int, seed: int, channels: int) -> np.ndarray:
    # A smooth gradient with mild noise compresses like a photo, unlike pure noise.
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 255, width, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 255, height, dtype=np.float32)[:, None, None]
    offsets = np.array([0, 40, 80, 120], dtype=np.float32)[:channels]
    base = (x + y) / 2 + offsets
    noise = rng.normal(0, 12, size=(height, width, channels)).astype(np.float32)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def make_image(
    width: int,
    height: int,
    seed: int,
    fmt: str = "JPEG",
    mode: str = "RGB",
    orientation: int | None = None,
) -> tuple[str, bytes]:
    """Return (mime type, encoded bytes) of a stored width x height image.

    With an EXIF orientation of 5 to 8 the displayed image is height x width.
    """
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    arr = _pixels(width, height, seed, channels)
    if mode == "RGBA":
        # Half-transparent alpha makes vLLM composite onto the background colour.
        arr[..., 3] = 128
    img = Image.fromarray(arr[..., 0] if mode == "L" else arr, mode=mode)
    buf = io.BytesIO()
    kwargs = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kwargs["exif"] = exif
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=90, **kwargs)
    else:
        img.save(buf, format=fmt, **kwargs)
    return f"image/{fmt.lower()}", buf.getvalue()


def _j(w: int, h: int, **kw) -> dict:
    return dict(width=w, height=h, **kw)


# Each setup is (label, list of image specs in one request).
EXT_SETUPS = [
    ("mixed-4", [_j(512, 512), _j(1280, 720), _j(1920, 1080), _j(3024, 4032)]),
    ("png-1920x1080-1", [_j(1920, 1080, fmt="PNG")]),
    ("png-1920x1080-4", [_j(1920, 1080, fmt="PNG")] * 4),
    ("png-rgba-1280x720-1", [_j(1280, 720, fmt="PNG", mode="RGBA")]),
    ("gray-1280x720-1", [_j(1280, 720, mode="L")]),
    ("exif6-4032x3024-1", [_j(4032, 3024, orientation=6)]),
    ("exif6-mixed-4", [_j(1920, 1080, orientation=6), _j(1920, 1080), _j(720, 1280, orientation=8), _j(512, 512, orientation=3)]),
    ("tiny-32x32-1", [_j(32, 32)]),
    ("wide-4000x40-1", [_j(4000, 40)]),
    ("webp-1920x1080-1", [_j(1920, 1080, fmt="WEBP")]),
]
