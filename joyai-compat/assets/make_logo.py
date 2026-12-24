"""Generate the JoyAI gradient logo (PNG + multi-resolution ICO)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
S = 1024  # supersampling resolution


def _lerp_stops(t: np.ndarray, stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    out = np.zeros(t.shape + (3,), dtype=np.float32)
    for c in range(3):
        xs = np.array([s[0] for s in stops], dtype=np.float32)
        ys = np.array([s[1][c] for s in stops], dtype=np.float32)
        out[..., c] = np.interp(t, xs, ys)
    return out


def build_logo() -> Image.Image:
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    # Diagonal gradient with four color stops: violet -> blue -> cyan -> mint
    t = np.clip((xx * 0.55 + yy * 0.45) / (S * 1.0), 0.0, 1.0)
    rgb = _lerp_stops(
        t,
        [
            (0.00, (140, 86, 255)),
            (0.32, (92, 116, 255)),
            (0.64, (36, 194, 255)),
            (1.00, (0, 224, 178)),
        ],
    )
    # Subtle radial highlight in the upper-left for depth
    glow = np.clip(1.0 - np.hypot((xx - S * 0.22) / (S * 0.62), (yy - S * 0.16) / (S * 0.62)), 0.0, 1.0)
    rgb += glow[..., None] * np.array([26.0, 22.0, 30.0], dtype=np.float32)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    # Rounded-square alpha mask
    mask = Image.new("L", (S, S), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, S - 1, S - 1), radius=224, fill=255)
    canvas = Image.fromarray(rgb, "RGB").convert("RGBA")
    canvas.putalpha(mask)

    # Soft inner rim light
    rim = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rim)
    rd.rounded_rectangle((10, 10, S - 11, S - 11), radius=216, outline=(255, 255, 255, 70), width=10)
    canvas = Image.alpha_composite(canvas, rim)

    # White play glyph with rounded corners
    glyph = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glyph)
    tri = [(404, 296), (404, 728), (772, 512)]
    gd.polygon(tri, fill=(255, 255, 255, 255))
    for cx, cy, r in [(404, 296, 18), (404, 728, 18), (772, 512, 22)]:
        gd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255))
    # Two short vertical bars on the left: video frames / editing cue
    gd.rounded_rectangle((270, 336, 322, 688), radius=26, fill=(255, 255, 255, 235))
    canvas = Image.alpha_composite(canvas, glyph)

    # Downsample for crisp anti-aliasing
    out = canvas.resize((256, 256), Image.Resampling.LANCZOS)
    # Re-apply crisp corner alpha to avoid halo from supersampling
    m256 = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(m256).rounded_rectangle((0, 0, 255, 255), radius=56, fill=255)
    alpha = np.minimum(np.asarray(out.getchannel("A")), np.asarray(m256))
    out.putalpha(Image.fromarray(alpha, "L"))
    return out


def main() -> None:
    logo = build_logo()
    png = HERE / "joyai_gradient_logo.png"
    ico = HERE / "joyai_gradient_logo.ico"
    logo.save(png)
    logo.save(
        ico,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print("PNG", png, png.stat().st_size)
    print("ICO", ico, ico.stat().st_size)


if __name__ == "__main__":
    main()
