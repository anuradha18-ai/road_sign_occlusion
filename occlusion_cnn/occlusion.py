"""Synthetic occluders: leaves, mud, graffiti and stickers/tape.

Every occluder is rendered as an RGB colour layer plus an alpha mask and then
alpha-composited over the sign.  An image is labelled *occluded* only if the
occluder covers at least ``min_coverage`` of the frame, so labels always match
what is visible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OCCLUDER_KINDS = ("leaf", "mud", "graffiti", "sticker")
_SS = 2  # supersampling factor for smoother edges

_LEAF_COLORS = [(46, 110, 38), (84, 130, 40), (120, 140, 40), (150, 110, 30), (110, 70, 30), (190, 150, 40)]
_GRAFFITI_COLORS = [(200, 30, 40), (15, 15, 15), (30, 60, 200), (245, 245, 245), (210, 40, 160), (170, 175, 180)]
_STICKER_COLORS = [(245, 245, 245), (20, 20, 20), (240, 200, 30), (40, 90, 200), (150, 150, 150), (200, 60, 60)]
_MUD_COLOR = np.array([92, 66, 42], dtype=np.float32)

Layer = tuple[np.ndarray, np.ndarray]  # (HxWx3 float32 colour, HxW float32 alpha in [0, 1])


@dataclass(frozen=True)
class OcclusionResult:
    image: np.ndarray  # HxWx3 uint8, occluded image
    coverage: float  # fraction of the frame covered by the occluder
    kind: int  # index into OCCLUDER_KINDS


def _canvas(size: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    canvas = Image.new("RGBA", (size * _SS, size * _SS), (0, 0, 0, 0))
    return canvas, ImageDraw.Draw(canvas)


def _to_layer(canvas: Image.Image, size: int) -> Layer:
    arr = np.asarray(canvas.resize((size, size), Image.LANCZOS), dtype=np.float32)
    return arr[..., :3], arr[..., 3] / 255.0


def _jitter(color: tuple[int, int, int], rng: np.random.Generator, amount: int = 18) -> tuple[int, int, int]:
    return tuple(int(np.clip(c + rng.integers(-amount, amount + 1), 0, 255)) for c in color)


def _rotate(points: np.ndarray, angle: float, cx: float, cy: float) -> list[tuple[float, float]]:
    cos, sin = math.cos(angle), math.sin(angle)
    xs = cx + points[:, 0] * cos - points[:, 1] * sin
    ys = cy + points[:, 0] * sin + points[:, 1] * cos
    return list(zip(xs.tolist(), ys.tolist()))


def _draw_leaf(size: int, rng: np.random.Generator) -> Layer:
    canvas, draw = _canvas(size)
    s = canvas.width
    for _ in range(int(rng.integers(1, 4))):
        length = s * rng.uniform(0.35, 0.7)
        width = length * rng.uniform(0.35, 0.55)
        cx, cy = rng.uniform(0.2, 0.8, size=2) * s
        angle = rng.uniform(0, 2 * math.pi)
        t = np.linspace(0, 1, 14)
        x = (t - 0.5) * length
        half_w = 0.5 * width * np.sin(math.pi * t) ** 0.9 * (1.0 - 0.25 * t)
        outline = np.concatenate([np.stack([x, half_w], 1), np.stack([x[::-1], -half_w[::-1]], 1)])
        color = _jitter(_LEAF_COLORS[int(rng.integers(len(_LEAF_COLORS)))], rng)
        draw.polygon(_rotate(outline, angle, cx, cy), fill=color + (255,))
        rib = _rotate(np.array([[-length / 2, 0.0], [length / 2, 0.0]]), angle, cx, cy)
        draw.line(rib, fill=tuple(int(c * 0.6) for c in color) + (255,), width=_SS)
    return _to_layer(canvas, size)


def _draw_mud(size: int, rng: np.random.Generator) -> Layer:
    s = size * _SS
    mask = Image.new("L", (s, s), 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = rng.uniform(0.25, 0.75, size=2) * s
    for _ in range(int(rng.integers(4, 9))):
        ox, oy = rng.normal(0, 0.12 * s, size=2)
        rx, ry = rng.uniform(0.08, 0.22, size=2) * s
        draw.ellipse([cx + ox - rx, cy + oy - ry, cx + ox + rx, cy + oy + ry], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(s * 0.02)).resize((size, size), Image.LANCZOS)
    alpha = np.clip((np.asarray(mask, dtype=np.float32) / 255.0 - 0.35) * 4.0, 0, 1)
    alpha *= rng.uniform(0.85, 1.0)
    texture = rng.uniform(0.75, 1.15, size=(size, size, 1)).astype(np.float32)
    tint = _MUD_COLOR + rng.integers(-12, 13, size=3)
    return np.clip(tint * texture, 0, 255), alpha


def _draw_graffiti(size: int, rng: np.random.Generator) -> Layer:
    canvas, draw = _canvas(size)
    s = canvas.width
    for _ in range(int(rng.integers(1, 4))):
        color = _GRAFFITI_COLORS[int(rng.integers(len(_GRAFFITI_COLORS)))] + (255,)
        width = max(2 * _SS, int(s * rng.uniform(0.04, 0.09)))
        point = rng.uniform(0.1, 0.9, size=2) * s
        angle = rng.uniform(0, 2 * math.pi)
        step = s * rng.uniform(0.15, 0.4)
        points = [tuple(point)]
        for _ in range(int(rng.integers(2, 6))):
            angle += rng.normal(0, 1.0)
            point = point + step * rng.uniform(0.5, 1.0) * np.array([math.cos(angle), math.sin(angle)])
            points.append(tuple(point))
        draw.line(points, fill=color, width=width, joint="curve")
        for px, py in (points[0], points[-1]):  # round caps
            draw.ellipse([px - width / 2, py - width / 2, px + width / 2, py + width / 2], fill=color)
    return _to_layer(canvas, size)


def _draw_sticker(size: int, rng: np.random.Generator, target_coverage: float | None = None) -> Layer:
    canvas, draw = _canvas(size)
    s = canvas.width
    area = target_coverage if target_coverage is not None else rng.uniform(0.06, 0.35)
    aspect = rng.uniform(0.4, 2.5)
    w, h = min(math.sqrt(area * aspect) * s, s), min(math.sqrt(area / aspect) * s, s)
    cx, cy = rng.uniform(0.3, 0.7, size=2) * s
    corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    color = _jitter(_STICKER_COLORS[int(rng.integers(len(_STICKER_COLORS)))], rng, 10)
    draw.polygon(_rotate(corners, rng.uniform(0, math.pi), cx, cy), fill=color + (255,))
    return _to_layer(canvas, size)


_DRAWERS: tuple[Callable[[int, np.random.Generator], Layer], ...] = (
    _draw_leaf, _draw_mud, _draw_graffiti, _draw_sticker,
)


class OcclusionGenerator:
    """Applies a random synthetic occluder to an HxWx3 uint8 image."""

    def __init__(self, min_coverage: float = 0.05, max_coverage: float = 0.60, max_attempts: int = 6):
        if not 0 < min_coverage < max_coverage <= 1:
            raise ValueError("require 0 < min_coverage < max_coverage <= 1")
        self.min_coverage = min_coverage
        self.max_coverage = max_coverage
        self.max_attempts = max_attempts

    def __call__(self, image: np.ndarray, rng: np.random.Generator, kind: int | None = None) -> OcclusionResult:
        """Occlude ``image``; ``kind`` forces an occluder type (default: random)."""
        size = image.shape[0]
        for _ in range(self.max_attempts):
            kind = int(rng.integers(len(_DRAWERS))) if kind is None else kind
            layer, alpha = _DRAWERS[kind](size, rng)
            coverage = float((alpha > 0.5).mean())
            if self.min_coverage <= coverage <= self.max_coverage:
                return self._composite(image, layer, alpha, coverage, kind)
        # Guaranteed fallback: a sticker sized to hit a valid coverage.
        target = float(rng.uniform(self.min_coverage * 1.5, min(self.max_coverage, 0.3)))
        layer, alpha = _draw_sticker(size, rng, target)
        coverage = float((alpha > 0.5).mean())
        return self._composite(image, layer, alpha, coverage, OCCLUDER_KINDS.index("sticker"))

    @staticmethod
    def _composite(image: np.ndarray, layer: np.ndarray, alpha: np.ndarray, coverage: float, kind: int) -> OcclusionResult:
        out = image.astype(np.float32) * (1 - alpha[..., None]) + layer * alpha[..., None]
        return OcclusionResult(np.clip(out, 0, 255).astype(np.uint8), coverage, kind)
