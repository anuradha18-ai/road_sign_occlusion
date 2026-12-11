"""Procedural road-sign generator used for offline smoke tests and CI.

8 classes = 4 shapes x 2 inner symbols.  It is NOT a replacement for GTSRB; it
exists so the whole pipeline can be exercised without downloading anything.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

NUM_SYNTHETIC_CLASSES = 8
_SHAPE_COLORS = [(200, 30, 30), (30, 70, 180), (235, 190, 20), (235, 235, 235)]
_SS = 4


def _regular_polygon(cx: float, cy: float, radius: float, sides: int, rotation: float) -> list[tuple[float, float]]:
    return [
        (cx + radius * math.cos(rotation + 2 * math.pi * k / sides),
         cy + radius * math.sin(rotation + 2 * math.pi * k / sides))
        for k in range(sides)
    ]


def _draw_shape(draw: ImageDraw.ImageDraw, shape: int, cx: float, cy: float, radius: float, fill) -> None:
    if shape == 0:
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=fill)
    else:
        sides, rotation = {1: (3, -math.pi / 2), 2: (8, math.pi / 8), 3: (4, 0.0)}[shape]
        draw.polygon(_regular_polygon(cx, cy, radius, sides, rotation), fill=fill)


def render_sign(class_id: int, size: int, rng: np.random.Generator) -> np.ndarray:
    s = size * _SS
    background = tuple(int(v) for v in rng.integers(50, 210, size=3))
    img = Image.new("RGB", (s, s), background)
    draw = ImageDraw.Draw(img)
    for _ in range(4):  # clutter so the background is not flat
        x0, y0 = rng.uniform(0, s, size=2)
        tone = tuple(int(np.clip(c + rng.integers(-40, 41), 0, 255)) for c in background)
        draw.rectangle([x0, y0, x0 + rng.uniform(0.2, 0.6) * s, y0 + rng.uniform(0.2, 0.6) * s], fill=tone)

    shape, symbol = divmod(class_id, 2)
    cx, cy = s / 2 + rng.uniform(-0.05, 0.05, size=2) * s
    radius = s * rng.uniform(0.36, 0.45)
    fill = tuple(int(np.clip(c + rng.integers(-20, 21), 0, 255)) for c in _SHAPE_COLORS[shape])
    _draw_shape(draw, shape, cx, cy, radius, (25, 25, 25))
    _draw_shape(draw, shape, cx, cy, radius * 0.84, fill)

    glyph = (255, 255, 255) if sum(fill) < 450 else (20, 20, 20)
    bar_w, bar_h = radius * 0.9, radius * 0.22
    if symbol == 1:
        bar_w, bar_h = bar_h, bar_w
    draw.rectangle([cx - bar_w / 2, cy - bar_h / 2, cx + bar_w / 2, cy + bar_h / 2], fill=glyph)

    arr = np.asarray(img.resize((size, size), Image.LANCZOS), dtype=np.float32)
    arr = arr * rng.uniform(0.7, 1.15) + rng.normal(0, 6, arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_synthetic_split(per_class: int, size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(NUM_SYNTHETIC_CLASSES), per_class)
    rng.shuffle(labels)
    images = np.stack([render_sign(int(c), size, rng) for c in labels])
    return images, labels.astype(np.int64)
