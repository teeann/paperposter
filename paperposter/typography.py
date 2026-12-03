"""Font loading and text rendering helpers."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR = Path(__file__).parent / "fonts"

# name -> (file, variation axes)
FONTS = {
    "bebas": ("BebasNeue-Regular.ttf", None),
    "oswald": ("Oswald.ttf", {"Weight": 500}),
    "oswald-light": ("Oswald.ttf", {"Weight": 300}),
    "oswald-bold": ("Oswald.ttf", {"Weight": 700}),
    "gothic": ("LeagueGothic.ttf", {"Width": 100}),
    "gothic-condensed": ("LeagueGothic.ttf", {"Width": 75}),
    "cinzel": ("Cinzel.ttf", {"Weight": 700}),
    "cinzel-black": ("Cinzel.ttf", {"Weight": 900}),
    "mono": ("JetBrainsMono.ttf", {"Weight": 500}),
    "anton": ("Anton.ttf", None),
    "monoton": ("Monoton.ttf", None),
    "chakra": ("ChakraPetch-Bold.ttf", None),
    "michroma": ("Michroma.ttf", None),
    "stencil": ("BigShouldersStencil.ttf", {"Weight": 900, "Optical size": 72}),
}


@lru_cache(maxsize=256)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a bundled font by short name, or any .ttf/.otf path."""
    size = max(1, int(round(size)))
    if name in FONTS:
        file, axes = FONTS[name]
        f = ImageFont.truetype(str(FONT_DIR / file), size)
        if axes:
            avail = f.get_variation_axes()
            names = [a["name"].decode() if isinstance(a["name"], bytes) else a["name"] for a in avail]
            f.set_variation_by_axes([axes.get(n, a["default"]) for n, a in zip(names, avail)])
        return f
    return ImageFont.truetype(name, size)


def has_glyph(f: ImageFont.FreeTypeFont, ch: str) -> bool:
    """True if the font has a real glyph for ch (not the .notdef box)."""
    m = f.getmask(ch)
    nd = f.getmask("\U0010FFFD")
    return not (m.size == nd.size and bytes(m) == bytes(nd))


def text_width(text: str, f: ImageFont.FreeTypeFont, tracking: float = 0.0) -> float:
    if not text:
        return 0.0
    if tracking == 0:
        return f.getlength(text)
    return sum(f.getlength(c) for c in text) + tracking * f.size * (len(text) - 1)


def render_text(text: str, f: ImageFont.FreeTypeFont, fill=(255, 255, 255, 255),
                tracking: float = 0.0, crop: str = "ink") -> Image.Image:
    """Render a single line to a transparent RGBA image.

    crop="ink"  -> tight bounding box of the drawn pixels
    crop="cap"  -> from cap-height to baseline (consistent line boxes)
    """
    asc, desc = f.getmetrics()
    pad = int(f.size * 0.3) + 4
    w = int(text_width(text, f, tracking)) + 2 * pad
    h = asc + desc + 2 * pad
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    base_y = pad + asc
    if tracking == 0:
        d.text((pad, base_y), text, font=f, fill=fill, anchor="ls")
    else:
        x = float(pad)
        for c in text:
            d.text((x, base_y), c, font=f, fill=fill, anchor="ls")
            x += f.getlength(c) + tracking * f.size
    if crop == "cap":
        cap = -f.getbbox("H", anchor="ls")[1]
        bbox = img.getbbox()
        if not bbox:
            return img
        top = min(base_y - cap, bbox[1])
        out = img.crop((bbox[0], top, bbox[2], max(base_y, bbox[3])))
        out.info["baseline"] = base_y - top  # distance from top edge to baseline
        out.info["cap"] = cap
        return out
    bbox = img.getbbox()
    return img.crop(bbox) if bbox else img


def gradient_fill(mask_img: Image.Image, colors, direction: str = "vertical") -> Image.Image:
    """Fill the alpha of mask_img with a multi-stop linear gradient."""
    w, h = mask_img.size
    cols = [np.array(hex_to_rgb(c), np.float32) for c in colors]
    n = len(cols)
    t = np.linspace(0, 1, h if direction == "vertical" else w, dtype=np.float32)
    seg = np.clip((t * (n - 1)), 0, n - 1 - 1e-6)
    i = seg.astype(int)
    frac = (seg - i)[:, None]
    stops = np.stack(cols)
    line = stops[i] * (1 - frac) + stops[np.minimum(i + 1, n - 1)] * frac
    if direction == "vertical":
        rgb = np.broadcast_to(line[:, None, :], (h, w, 3))
    else:
        rgb = np.broadcast_to(line[None, :, :], (h, w, 3))
    out = Image.fromarray(rgb.astype(np.uint8), "RGB").convert("RGBA")
    out.putalpha(mask_img.getchannel("A"))
    return out


def glow(img: Image.Image, color, radius: float, strength: float = 1.0) -> Image.Image:
    """Return a blurred, colored glow layer the size of img (with padding baked in)."""
    a = img.getchannel("A").filter(ImageFilter.GaussianBlur(radius))
    if strength != 1.0:
        a = a.point(lambda v: min(255, int(v * strength)))
    layer = Image.new("RGBA", img.size, hex_to_rgb(color) + (0,))
    layer.putalpha(a)
    return layer


def pad_image(img: Image.Image, pad: int) -> Image.Image:
    out = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    out.paste(img, (pad, pad))
    return out


def hex_to_rgb(c) -> tuple:
    if isinstance(c, (tuple, list)):
        return tuple(int(v) for v in c[:3])
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def wrap_words(text: str, f, max_w: float, tracking: float = 0.0) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for wd in words:
        trial = (cur + " " + wd).strip()
        if cur and text_width(trial, f, tracking) > max_w:
            lines.append(cur)
            cur = wd
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines
