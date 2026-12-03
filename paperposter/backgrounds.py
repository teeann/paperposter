"""Procedural cinematic key art. Every generator returns an RGB float array in [0, 1]."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .typography import font, has_glyph, hex_to_rgb


def _rgb(c) -> np.ndarray:
    return np.array(hex_to_rgb(c), np.float32) / 255.0


def fbm(h: int, w: int, rng, octaves: int = 5, base: int = 3, persistence: float = 0.55):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        small = rng.random((max(2, int(n * h / w)), n)).astype(np.float32)
        up = Image.fromarray(small, "F").resize((w, h), Image.BICUBIC)
        out += amp * np.asarray(up, np.float32)
        tot += amp
        amp *= persistence
    out /= tot
    return np.clip((out - out.min()) / (np.ptp(out) + 1e-6), 0, 1)


def _grid(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return x / w, y / h


def _vgrad(h, w, top, bottom, power=1.0):
    t = (np.linspace(0, 1, h, dtype=np.float32) ** power)[:, None, None]
    return np.broadcast_to(_rgb(top) * (1 - t) + _rgb(bottom) * t, (h, w, 3)).copy()


def _layer_to_arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img, np.float32) / 255.0


def _screen(a, b):
    return 1 - (1 - a) * (1 - b)


# --------------------------------------------------------------------------- themes

def noir(w, h, rng, th, cfg):
    x, y = _grid(h, w)
    img = _vgrad(h, w, "#0b0b0d", "#050506")
    # spotlight cone from above
    sx, sy = 0.62, -0.15
    ang = np.arctan2(x - sx, (y - sy) * h / w)
    cone = np.exp(-((ang + 0.12) / 0.33) ** 2)
    dist = np.sqrt((x - sx) ** 2 + ((y - sy) * h / w) ** 2)
    cone *= np.exp(-dist * 0.9)
    # venetian-blind shadows across the beam
    u = (x * 0.55 + y * h / w * 0.85)
    blinds = 0.55 + 0.45 * (np.sin(u * 70) > -0.2)
    smoke = fbm(h, w, rng, 6, 3)
    light = cone * blinds * (0.65 + 0.5 * smoke)
    img += light[..., None] * np.array([0.92, 0.90, 0.86], np.float32) * 0.85
    # accent haze near the horizon
    haze = np.exp(-((y - 0.62) / 0.12) ** 2) * (0.4 + 0.6 * fbm(h, w, rng, 4, 2))
    img = _screen(img, haze[..., None] * _rgb(th["accent"]) * 0.45)
    # lone figure silhouette under the light
    sil = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(sil)
    cx, base = int(w * 0.6), int(h * 0.60)
    s = w * 0.052
    U = lambda k: base - s * k  # noqa: E731  (height above the feet, in head units)
    d.ellipse([cx - s * 0.36, U(6.05), cx + s * 0.36, U(5.15)], fill=255)          # head
    d.rectangle([cx - s * 0.16, U(5.3), cx + s * 0.16, U(4.85)], fill=255)          # neck
    d.polygon([(cx - s * 0.42, U(6.0)), (cx + s * 0.42, U(6.0)), (cx + s * 0.36, U(6.55)),
               (cx - s * 0.36, U(6.55))], fill=255)                                 # hat crown
    d.ellipse([cx - s * 0.95, U(6.12), cx + s * 0.95, U(5.88)], fill=255)          # hat brim
    d.polygon([(cx - s * 0.35, U(5.0)), (cx + s * 0.35, U(5.0)), (cx + s * 1.05, U(4.7)),
               (cx + s * 1.12, U(4.3)), (cx + s * 0.98, U(2.2)), (cx + s * 0.88, U(1.6)),
               (cx - s * 0.88, U(1.6)), (cx - s * 0.98, U(2.2)), (cx - s * 1.12, U(4.3)),
               (cx - s * 1.05, U(4.7))], fill=255)                                  # trench coat
    d.polygon([(cx - s * 0.62, U(1.7)), (cx - s * 0.12, U(1.7)), (cx - s * 0.18, U(0)),
               (cx - s * 0.5, U(0))], fill=255)                                     # left leg
    d.polygon([(cx + s * 0.12, U(1.7)), (cx + s * 0.62, U(1.7)), (cx + s * 0.5, U(0)),
               (cx + s * 0.18, U(0))], fill=255)                                    # right leg
    sil = sil.filter(ImageFilter.GaussianBlur(1.2))
    m = _layer_to_arr(sil)[..., None]
    img = img * (1 - m) + m * 0.015
    # long shadow
    shadow = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shadow).polygon(
        [(cx - s, base), (cx + s, base), (int(cx - s * 3), h), (int(cx - s * 9), h)], fill=170)
    shadow = _layer_to_arr(shadow.filter(ImageFilter.GaussianBlur(w * 0.01)))[..., None]
    img *= 1 - shadow * 0.8
    return img


def neon(w, h, rng, th, cfg):
    x, y = _grid(h, w)
    hz = 0.56
    sky = _vgrad(h, w, "#090418", "#3a0b4f", 1.4)
    sky = np.where((y < hz)[..., None], sky + np.exp(-((y - hz) / 0.08) ** 2)[..., None] * _rgb("#ff3d9a") * 0.6, sky)
    # stars
    stars = (rng.random((h, w)) > 0.9985).astype(np.float32) * rng.random((h, w))
    sky += (stars * (y < hz))[..., None] * 0.9
    # sun with horizontal cut stripes
    cx, cy, r = 0.5, hz - 0.11, 0.26
    dx, dy = x - cx, (y - cy) * h / w
    inside = (dx ** 2 + dy ** 2) < r ** 2
    t = np.clip((y - (cy - r * w / h)) / (2 * r * w / h), 0, 1)[..., None]
    sun = _rgb("#ffe259") * (1 - t) + _rgb("#ff2f7d") * t
    rel = (y - cy) / (r * w / h)
    stripe = ~((rel > 0.05) & (np.sin(rel * 26 + rel ** 2 * 20) > 0.55 - rel * 0.4))
    m = (inside & stripe & (y < hz)).astype(np.float32)[..., None]
    sunglow = np.exp(-np.sqrt(dx ** 2 + dy ** 2) / 0.22)[..., None] * _rgb("#ff2f7d") * 0.55
    sky = _screen(sky, sunglow * (y < hz)[..., None])
    sky = sky * (1 - m) + sun * m
    # mountains silhouette
    ridge = hz - 0.05 - 0.09 * fbm(1, w, rng, 5, 3)[0] ** 1.5
    mount = (y > ridge[None, :]) & (y < hz)
    sky = np.where(mount[..., None], _rgb("#12051f") + (y - ridge[None, :])[..., None] * 0.0, sky)
    # floor
    floor = _vgrad(h, w, "#16052a", "#05010b")
    img = np.where((y >= hz)[..., None], floor, sky)
    # perspective grid on a glow layer
    grid = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(grid)
    hy = int(hz * h)
    lw = max(2, w // 450)
    for k in range(-24, 25):
        d.line([(w / 2, hy), (w / 2 + k * w * 0.16, h)], fill=255, width=lw)
    for k in range(200):
        yy = hy + (h - hy) * 1.15 / (1 + k * 0.42)
        if yy - hy < 2:
            break
        if yy <= h:
            d.line([(0, yy), (w, yy)], fill=255, width=lw)
    g = _layer_to_arr(grid)
    fade = np.clip((y - hz) / (1 - hz), 0, 1) ** 0.6
    gb = _layer_to_arr(grid.filter(ImageFilter.GaussianBlur(w * 0.006)))
    gcol = _rgb(th["accent2"])
    img = _screen(img, ((g * 0.9 + gb * 1.6) * fade)[..., None] * gcol)
    return img


def rain(w, h, rng, th, cfg):
    img = _vgrad(h, w, "#000302", "#010604")
    chars = cfg.get("rain_text") or "S_t=S_{t-1}(I-βkkᵀ)+βvkᵀ ∇∑∂λ01"
    size = int(w * 0.022)
    f = font("mono", size)
    chars = [c for c in chars if not c.isspace() and has_glyph(f, c)] or list("01")
    layer = Image.new("L", (w, h), 0)
    heads = Image.new("L", (w, h), 0)
    d, dh = ImageDraw.Draw(layer), ImageDraw.Draw(heads)
    cols = int(w / (size * 0.75))
    rows = int(h / (size * 1.05)) + 1
    for c in range(cols):
        for _ in range(rng.integers(1, 3)):
            length = int(rng.integers(6, rows))
            head = int(rng.integers(0, rows + length // 2))
            depth = rng.uniform(0.35, 1.0)
            for i in range(length):
                r = head - i
                if r < 0 or r >= rows:
                    continue
                val = int(255 * depth * (1 - i / length) ** 1.6)
                ch = chars[rng.integers(0, len(chars))]
                pos = (c * size * 0.75 + size * 0.1, r * size * 1.05)
                (dh if i == 0 else d).text(pos, ch, font=f, fill=val if i else int(255 * depth))
    a = _layer_to_arr(layer)
    hd = _layer_to_arr(heads)
    blur = _layer_to_arr(Image.fromarray((np.clip(a + hd, 0, 1) * 255).astype(np.uint8))
                         .filter(ImageFilter.GaussianBlur(size * 0.35)))
    col = _rgb(th["accent"])
    img = _screen(img, a[..., None] * col * 0.7)
    img = _screen(img, blur[..., None] * col * 0.5)
    img = _screen(img, hd[..., None] * np.array([0.7, 0.95, 0.8], np.float32) * 0.8)
    return img


def space(w, h, rng, th, cfg):
    x, y = _grid(h, w)
    img = np.zeros((h, w, 3), np.float32) + _rgb("#020308")
    n1 = fbm(h, w, rng, 7, 2)
    n2 = fbm(h, w, rng, 6, 3)
    neb = np.clip(n1 * 1.4 - 0.45, 0, 1) ** 1.8
    neb2 = np.clip(n2 * 1.4 - 0.55, 0, 1) ** 2
    img += neb[..., None] * _rgb(th["accent"]) * 0.9 + neb2[..., None] * _rgb(th["accent2"]) * 0.8
    # stars (two sizes)
    st = (rng.random((h, w)) > 0.9975).astype(np.float32) * rng.uniform(0.3, 1, (h, w))
    big = Image.new("L", (w, h), 0)
    db = ImageDraw.Draw(big)
    for _ in range(70):
        px, py, r = rng.uniform(0, w), rng.uniform(0, h * 0.7), rng.uniform(1, max(1.5, w / 450))
        db.ellipse([px - r, py - r, px + r, py + r], fill=int(rng.uniform(150, 255)))
    bg = _layer_to_arr(big)
    bgl = _layer_to_arr(big.filter(ImageFilter.GaussianBlur(w / 220)))
    img = _screen(img, (st + bg + bgl * 1.5)[..., None] * np.array([0.9, 0.95, 1.0], np.float32))
    # planet horizon
    cx, cy, r = 0.5, 1.30, 0.95
    dd = np.sqrt((x - cx) ** 2 + ((y - cy) * h / w) ** 2)
    planet = (dd < r).astype(np.float32)
    rim = np.exp(-np.abs(dd - r) / 0.012) * (1 - 0.6 * np.abs(x - 0.5))
    atmo = np.exp(-np.clip(dd - r, 0, None) / 0.06) * (dd >= r)
    surf = fbm(h, w, rng, 5, 6) * 0.05
    img = img * (1 - planet[..., None]) + planet[..., None] * (surf[..., None] + _rgb("#05070d"))
    img = _screen(img, (rim * 1.1)[..., None] * _rgb("#cfe6ff"))
    img = _screen(img, (atmo * 0.55)[..., None] * _rgb(th["accent2"]))
    return img


def blueprint(w, h, rng, th, cfg):
    x, y = _grid(h, w)
    img = _vgrad(h, w, "#0a2a55", "#061a36")
    layer = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(layer)
    step = w / 40
    for i in range(int(w / step) + 1):
        d.line([(i * step, 0), (i * step, h)], fill=40 if i % 5 else 90, width=1)
    for j in range(int(h / step) + 1):
        d.line([(0, j * step), (w, j * step)], fill=40 if j % 5 else 90, width=1)
    # a layered network diagram (like an architecture figure)
    layers = [rng.integers(3, 7) for _ in range(5)]
    ys = np.linspace(0.33, 0.60, len(layers))
    nodes = []
    for L, yy in zip(layers, ys):
        xs = np.linspace(0.5 - 0.07 * (L - 1) / 2 * 1.6, 0.5 + 0.07 * (L - 1) / 2 * 1.6, L)
        nodes.append([(xx * w, yy * h) for xx in xs])
    lw = max(2, w // 500)
    for a, b in zip(nodes[:-1], nodes[1:]):
        for p in a:
            for q in b:
                if rng.random() < 0.55:
                    d.line([p, q], fill=150, width=lw)
    r = w * 0.018
    for row in nodes:
        for (px, py) in row:
            d.ellipse([px - r, py - r, px + r, py + r], outline=255, width=lw * 2, fill=0)
            d.ellipse([px - r * 0.35, py - r * 0.35, px + r * 0.35, py + r * 0.35], fill=220)
    # dimension lines + notes
    fm = font("mono", int(w * 0.014))
    notes = cfg.get("rain_text") or "S_t = S_{t-1}(I - β k kᵀ) + β v kᵀ"
    notes = "".join(c for c in notes if c == " " or has_glyph(fm, c))
    d.text((w * 0.06, h * 0.29), "FIG. 1 — " + notes[:48], font=fm, fill=170)
    d.line([(w * 0.06, h * 0.645), (w * 0.94, h * 0.645)], fill=150, width=lw)
    for xx in (0.06, 0.94):
        d.line([(w * xx, h * 0.635), (w * xx, h * 0.655)], fill=150, width=lw)
    d.text((w * 0.5, h * 0.64), "O(n) · LINEAR TIME", font=fm, fill=170, anchor="md")
    a = _layer_to_arr(layer)
    gl = _layer_to_arr(layer.filter(ImageFilter.GaussianBlur(w / 300)))
    img = _screen(img, (a * 0.75 + gl * 0.6)[..., None] * _rgb("#cfe7ff"))
    paper = fbm(h, w, rng, 6, 4)
    img *= (0.9 + 0.12 * paper)[..., None]
    return img


def ember(w, h, rng, th, cfg):
    x, y = _grid(h, w)
    img = _vgrad(h, w, "#060302", "#140603")
    turb = fbm(h, w, rng, 6, 3)
    fire = np.clip((y - 0.22) * 1.9 + (turb - 0.5) * 1.1, 0, 1) ** 1.8
    t = fire[..., None]
    col = _rgb("#7a1200") * (1 - t) + _rgb("#ff9a1f") * t
    img = _screen(img, col * fire[..., None] * 1.05)
    # sparks with streaks
    sp = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(sp)
    for _ in range(260):
        px, py = rng.uniform(0, w), rng.uniform(0.05 * h, h)
        ln = rng.uniform(4, 30) * w / 1350
        ang = rng.uniform(-0.5, 0.5)
        width = max(1, int(rng.uniform(1, 3.5) * w / 1350))
        d.line([(px, py), (px + np.sin(ang) * ln, py - np.cos(ang) * ln)],
               fill=int(rng.uniform(120, 255)), width=width)
    s = _layer_to_arr(sp)
    sg = _layer_to_arr(sp.filter(ImageFilter.GaussianBlur(w / 260)))
    img = _screen(img, (s + sg * 2)[..., None] * _rgb("#ffb347"))
    return img


def key_art(w, h, rng, th, cfg):
    path = cfg["key_art"]
    src = Image.open(path).convert("RGB")
    src = ImageOps.fit(src, (w, h), Image.LANCZOS,
                       centering=tuple(cfg.get("key_art_focus", (0.5, 0.4))))
    arr = np.asarray(src, np.float32) / 255.0
    grade = cfg.get("key_art_grade", "duotone")
    if grade == "none":
        return arr
    lum = arr @ np.array([0.299, 0.587, 0.114], np.float32)
    lum = np.clip((lum - 0.04) / 0.9, 0, 1) ** 1.1
    if grade == "mono":
        out = np.repeat(lum[..., None], 3, 2)
    elif grade == "tint":  # light touch for AI art that already follows the palette
        lo, hi = _rgb(th["duo"][0]), _rgb(th["duo"][1])
        duo = lo * (1 - lum[..., None]) + hi * lum[..., None]
        out = arr * 0.75 + duo * 0.25
    else:
        lo, hi = _rgb(th["duo"][0]), _rgb(th["duo"][1])
        out = lo * (1 - lum[..., None]) + hi * lum[..., None]
        out = out * 0.82 + arr * 0.18
    return out


GENERATORS = {
    "noir": noir,
    "neon": neon,
    "rain": rain,
    "space": space,
    "blueprint": blueprint,
    "ember": ember,
}
