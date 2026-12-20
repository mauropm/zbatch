#!/usr/bin/env python3
"""Generate 10 distinct sample reference images for input/.

Each image is a 512x512 PNG with a unique gradient, geometric pattern and a
label, so generated results are easy to eyeball during testing.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent.parent / "input"
SIZE = 512

PALETTES = [
    ((255, 94, 98), (255, 195, 113)),
    ((46, 134, 222), (116, 185, 255)),
    ((0, 188, 212), (128, 222, 234)),
    ((156, 136, 255), (205, 180, 255)),
    ((255, 159, 243), (255, 195, 240)),
    ((0, 210, 106), (84, 243, 176)),
    ((253, 121, 168), (255, 178, 205)),
    ((255, 177, 66), (255, 214, 156)),
    ((99, 110, 114), (178, 190, 195)),
    ((106, 90, 205), (147, 130, 220)),
]


def make_image(index: int, start: tuple[int, int, int], end: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (SIZE, SIZE))
    draw = ImageDraw.Draw(img)
    # vertical gradient
    for y in range(SIZE):
        t = y / (SIZE - 1)
        color = tuple(int(start[c] + (end[c] - start[c]) * t) for c in range(3))
        draw.line([(0, y), (SIZE, y)], fill=color)
    # concentric rings
    cx, cy = SIZE // 2, SIZE // 2
    for radius in range(40, 240, 40):
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            outline=(255, 255, 255, 160),
            width=3,
        )
    # radial spokes
    for angle in range(0, 360, 30):
        rad = math.radians(angle)
        draw.line(
            [
                (cx, cy),
                (cx + int(230 * math.cos(rad)), cy + int(230 * math.sin(rad))),
            ],
            fill=(20, 20, 30),
            width=2,
        )
    # label
    label = f"REF {index:02d}"
    draw.rounded_rectangle([140, 226, 372, 286], radius=12, fill=(15, 15, 25))
    draw.text((cx, 256), label, fill=(255, 255, 255), anchor="mm",
              font_size=36)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for index, (start, end) in enumerate(PALETTES, start=1):
        path = OUT_DIR / f"img-{index:02d}.png"
        make_image(index, start, end).save(path, "PNG")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
