"""Compose a one-sheet movie poster from a config dict."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import backgrounds
from .themes import THEMES
from .typography import (font, glow, gradient_fill, hex_to_rgb, pad_image, render_text,
                         text_width, wrap_words)

ASPECT = 40 / 27  # standard US one-sheet (27x40 in)


# --------------------------------------------------------------------------- helpers

def _rgba(c, a=255):
    return hex_to_rgb(c) + (a,)


def _paste_center(canvas, img, cx, top):
    canvas.alpha_composite(img, (int(round(cx - img.width / 2)), int(round(top))))


def _finish(arr: np.ndarray, rng, grain: float) -> np.ndarray:
    h, w, _ = arr.shape
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    vign = 1 - 0.55 * np.clip(np.sqrt(x ** 2 * 0.8 + yy ** 2 * 0.55) - 0.35, 0, 1) ** 1.5
    top = 1 - 0.55 * np.clip(1 - y / 0.16, 0, 1) ** 1.6
    bottom = 1 - 0.92 * np.clip((y - 0.60) / 0.40, 0, 1) ** 1.3
    arr = arr * (vign * top * bottom)[..., None]
    if grain > 0:
        arr = arr + rng.normal(0, 0.03 * grain, (h, w, 1)).astype(np.float32)
    return np.clip(arr, 0, 1)


def _star(draw, cx, cy, r, fill):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.42
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    draw.polygon(pts, fill=fill)


# --------------------------------------------------------------------------- blocks

def title_block(cfg, th, W):
    title = str(cfg["title"]).upper() if cfg.get("title_uppercase", True) else str(cfg["title"])
    fname = cfg.get("title_font") or th["title_font"]
    tracking = th["title_tracking"]
    max_w = W * 0.88
    max_size = W * float(cfg.get("title_max_size", 0.24))

    def fit(line):
        s = max_size
        w1 = text_width(line, font(fname, 100), tracking) / 100
        return min(s, max_w / max(w1, 1e-6))

    if "\n" in title:
        lines = [l.strip() for l in title.split("\n") if l.strip()]
    else:
        lines = [title]
        if fit(title) < W * 0.11 and " " in title:
            words = title.split()
            best = min(range(1, len(words)),
                       key=lambda k: abs(text_width(" ".join(words[:k]), font(fname, 100), tracking)
                                         - text_width(" ".join(words[k:]), font(fname, 100), tracking)))
            lines = [" ".join(words[:best]), " ".join(words[best:])]
    size = min(fit(l) for l in lines)
    imgs = []
    for line in lines:
        f = font(fname, size)
        im = render_text(line, f, (255, 255, 255, 255), tracking, crop="cap")
        fill = cfg.get("title_colors") or th["title_fill"]
        im = gradient_fill(im, fill) if len(fill) > 1 else gradient_fill(im, fill * 2)
        imgs.append(im)
    gap = int(size * 0.12)
    bw = max(i.width for i in imgs)
    bh = sum(i.height for i in imgs) + gap * (len(imgs) - 1)
    block = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    y = 0
    for im in imgs:
        block.alpha_composite(im, ((bw - im.width) // 2, y))
        y += im.height + gap
    pad = int(size * 0.5)
    block = pad_image(block, pad)
    out = Image.new("RGBA", block.size, (0, 0, 0, 0))
    # drop shadow for legibility, then optional neon glow
    shadow = glow(block, "#000000", size * 0.08, 1.6)
    out.alpha_composite(shadow, (0, int(size * 0.03)))
    gcol = cfg.get("title_glow", th["title_glow"])
    if gcol:
        out.alpha_composite(glow(block, gcol, size * 0.22, 1.4))
        out.alpha_composite(glow(block, gcol, size * 0.06, 1.2))
    out.alpha_composite(block)
    return out, pad


def billing_block(cfg, th, W):
    """Classic condensed credit block with small stacked role words."""
    col = _rgba(cfg.get("billing_color") or th["text"], 235)
    name_size = W * 0.034
    fn = font("gothic-condensed", name_size)
    cap = -fn.getbbox("H", anchor="ls")[1]
    fr = font("gothic-condensed", cap * 0.62)

    def role_img(text):
        words = text.upper().split()
        if len(words) > 1:
            k = max(1, len(words) // 2)
            lines = [" ".join(words[:k]), " ".join(words[k:])]
        else:
            lines = words
        rendered = [render_text(l, fr, col, 0.04, crop="cap") for l in lines]
        gap = max(1, int(cap * 0.08))
        h = sum(r.height for r in rendered) + gap * (len(rendered) - 1)
        w = max(r.width for r in rendered)
        im = Image.new("RGBA", (w, max(h, 1)), (0, 0, 0, 0))
        y = 0
        for r in rendered:
            im.alpha_composite(r, ((w - r.width) // 2, y))
            y += r.height + gap
        if im.height > cap:
            im = im.resize((im.width, int(cap)), Image.LANCZOS)
        return im

    def name_img(text):
        return render_text(text.upper(), fn, col, 0.02, crop="cap")

    groups = []  # each group = list of images that should stay on one line
    studio, lab = cfg.get("studio"), cfg.get("lab")
    if studio:
        groups.append([name_img(studio), role_img("presents")])
    if lab:
        groups.append([role_img("a"), name_img(lab), role_img("production")])
    authors = [str(a) for a in cfg.get("authors") or []]
    if authors:
        groups.append([role_img("a film by"), name_img(authors[0])])
    groups.append([name_img(f'"{cfg["title"]}"')])
    if len(authors) > 1:
        groups.append([role_img("starring")] + [name_img(a) for a in authors[1:]])
    elif authors:
        groups.append([role_img("starring"), name_img(authors[0])])
    for role, names in (cfg.get("credits") or {}).items():
        names = names if isinstance(names, list) else [names]
        groups.append([role_img(role)] + [name_img(str(n)) for n in names])

    block_w = W * 0.86
    gap = name_size * 0.35
    max_native = block_w / 0.72  # allow up to ~28% horizontal squeeze
    lines, cur, cur_w = [], [], 0.0
    for g in groups:
        gw = sum(i.width for i in g) + gap * (len(g) - 1)
        add = gw + (gap * 1.6 if cur else 0)
        if cur and cur_w + add > max_native:
            lines.append(cur)
            cur, cur_w = [], 0.0
            add = gw
        cur.append(g)
        cur_w += add
    if cur:
        lines.append(cur)

    rendered = []
    for line in lines:
        items = []
        for gi, g in enumerate(line):
            if gi:
                items.append(gap * 1.6)
            for ii, im in enumerate(g):
                if ii:
                    items.append(gap)
                items.append(im)
        native = int(sum(i if isinstance(i, float) else i.width for i in items)) + 2
        imgs = [i for i in items if not isinstance(i, float)]
        base = lambda i: i.info.get("baseline", i.height)  # noqa: E731
        asc = max(base(i) for i in imgs)
        desc = max(i.height - base(i) for i in imgs)
        im = Image.new("RGBA", (native, int(asc + desc) + 2), (0, 0, 0, 0))
        x = 0.0
        for it in items:
            if isinstance(it, float):
                x += it
            else:
                im.alpha_composite(it, (int(x), int(asc - base(it)) + 1))
                x += it.width
        target = block_w if native > block_w * 0.8 else native
        im = im.resize((int(min(target, block_w)), im.height), Image.LANCZOS)
        rendered.append(im)
    lg = int(cap * 0.18)
    bh = sum(r.height for r in rendered) + lg * (len(rendered) - 1)
    out = Image.new("RGBA", (int(block_w) + 2, bh), (0, 0, 0, 0))
    y = 0
    for r in rendered:
        out.alpha_composite(r, ((out.width - r.width) // 2, y))
        y += r.height + lg
    return out


def laurel(cfg_item, th, W, color):
    """Festival laurel wreath with up to three lines of text inside."""
    S = int(W * 0.30)
    ss = 3  # supersample
    big = S * ss
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    col = _rgba(color)
    cx, cy, R = big * 0.5, big * 0.52, big * 0.38
    leaf_l, leaf_w = big * 0.085, big * 0.032
    branch = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    db = ImageDraw.Draw(branch)
    angs = np.linspace(math.radians(118), math.radians(235), 11)
    db.arc([cx - R, cy - R, cx + R, cy + R], math.degrees(angs[0]) - 4, math.degrees(angs[-1]),
           fill=col, width=max(2, int(big * 0.007)))
    for i, a in enumerate(angs):
        px, py = cx + R * math.cos(a), cy + R * math.sin(a)
        scale = 0.65 + 0.35 * (1 - i / len(angs))
        for side in (-1, 1):
            leaf = Image.new("RGBA", (int(leaf_l * 2), int(leaf_l * 2)), (0, 0, 0, 0))
            ld = ImageDraw.Draw(leaf)
            L, Wd = leaf_l * scale, leaf_w * scale
            ld.ellipse([leaf_l - L / 2, leaf_l - Wd / 2, leaf_l + L / 2, leaf_l + Wd / 2], fill=col)
            tangent = math.degrees(a) + 90  # direction along arc (upwards)
            rot = -(tangent + side * 38)
            leaf = leaf.rotate(rot, resample=Image.BICUBIC, expand=False)
            off = side * leaf_l * 0.45
            ox = px + math.cos(a) * off + math.cos(a - math.pi / 2) * L * 0.25
            oy = py + math.sin(a) * off + math.sin(a - math.pi / 2) * L * 0.25
            branch.alpha_composite(leaf, (int(ox - leaf_l), int(oy - leaf_l)))
    img.alpha_composite(branch)
    img.alpha_composite(branch.transpose(Image.FLIP_LEFT_RIGHT))
    img = img.resize((S, S), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    if isinstance(cfg_item, str):
        cfg_item = {"main": cfg_item}
    top, main, bottom = cfg_item.get("top", "Official Selection"), cfg_item.get("main", ""), cfg_item.get("bottom", "")
    ft = font("oswald", S * 0.055)
    fm = font("bebas", S * 0.16)
    fb = font("oswald", S * 0.05)
    # shrink main text to fit inside the wreath
    while text_width(main.upper(), fm, 0.02) > S * 0.5 and fm.size > 8:
        fm = font("bebas", fm.size * 0.92)
    ys = S * 0.52
    if top:
        im = render_text(top.upper(), ft, col, 0.12)
        img.alpha_composite(im, (int(S / 2 - im.width / 2), int(ys - fm.size * 0.55 - im.height - S * 0.02)))
    im = render_text(main.upper(), fm, col, 0.02, crop="cap")
    img.alpha_composite(im, (int(S / 2 - im.width / 2), int(ys - im.height / 2)))
    if bottom:
        ib = render_text(bottom.upper(), fb, col, 0.12)
        img.alpha_composite(ib, (int(S / 2 - ib.width / 2), int(ys + im.height / 2 + S * 0.03)))
    return img


def quotes_row(quotes, th, W, color):
    n = len(quotes)
    colw = W * 0.88 / n
    fq = font("oswald", W * 0.024)
    fs = font("oswald-light", W * 0.0155)
    cells = []
    for q in quotes:
        q = {"text": q} if isinstance(q, str) else q
        lines = wrap_words(f'“{q.get("text", "").upper()}”', fq, colw * 0.9, 0.02)
        ims = []
        stars = int(q.get("stars", 0) or 0)
        if stars:
            r = W * 0.011
            st = Image.new("RGBA", (int(stars * r * 2.6), int(r * 2.2)), (0, 0, 0, 0))
            sd = ImageDraw.Draw(st)
            for i in range(stars):
                _star(sd, r * 1.3 + i * r * 2.6, r * 1.15, r, _rgba(th["accent2"] if th["accent2"] != th["accent"] else color))
            ims.append(st)
        ims += [render_text(l, fq, _rgba(color), 0.02, crop="cap") for l in lines]
        if q.get("source"):
            ims.append(render_text(str(q["source"]).upper(), fs, _rgba(color, 200), 0.18))
        gap = int(W * 0.008)
        h = sum(i.height for i in ims) + gap * (len(ims) - 1)
        cell = Image.new("RGBA", (int(colw), h), (0, 0, 0, 0))
        y = 0
        for i in ims:
            cell.alpha_composite(i, (int((colw - i.width) / 2), y))
            y += i.height + gap
        cells.append(cell)
    h = max(c.height for c in cells)
    row = Image.new("RGBA", (int(W * 0.88), h), (0, 0, 0, 0))
    d = ImageDraw.Draw(row)
    for i, c in enumerate(cells):
        row.alpha_composite(c, (int(i * colw), 0))
        if i:
            d.line([(i * colw, h * 0.1), (i * colw, h * 0.9)], fill=_rgba(color, 90), width=max(1, W // 900))
    return row


def rating_box(rating, th, W, color):
    if isinstance(rating, str):
        rating = {"grade": rating}
    grade = str(rating.get("grade", "R")).upper()
    text = str(rating.get("text", "")).upper()
    bh = int(W * 0.06)
    fg = font("bebas", bh * 0.95)
    ft = font("oswald", bh * 0.165)
    lines = wrap_words(text, ft, W * 0.25, 0.03)[:4] if text else []
    tw = max([int(text_width(l, ft, 0.03)) for l in lines] + [0])
    gw = int(max(bh * 0.9, text_width(grade, fg) + bh * 0.3))
    bw = gw + (tw + int(bh * 0.3) if lines else 0)
    lw = max(2, W // 600)
    box = Image.new("RGBA", (bw + lw * 2, bh + lw * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(box)
    c = _rgba(color)
    d.rectangle([0, 0, box.width - 1, box.height - 1], outline=c, width=lw)
    d.rectangle([lw, lw, lw + gw, box.height - lw - 1], fill=c)
    gi = render_text(grade, fg, (0, 0, 0, 255), 0, crop="cap")
    box.alpha_composite(gi, (int(lw + gw / 2 - gi.width / 2), int(box.height / 2 - gi.height / 2)))
    y = (box.height - len(lines) * ft.size * 1.15) / 2
    for l in lines:
        li = render_text(l, ft, c, 0.03, crop="cap")
        box.alpha_composite(li, (lw + gw + int(bh * 0.15), int(y + (ft.size * 1.15 - li.height) / 2)))
        y += ft.size * 1.15
    return box


# --------------------------------------------------------------------------- main entry

def render(cfg: dict) -> Image.Image:
    theme_name = cfg.get("theme", "noir")
    if theme_name not in THEMES:
        raise ValueError(f"unknown theme {theme_name!r}; choose from {', '.join(THEMES)}")
    th = dict(THEMES[theme_name])
    for k in ("accent", "accent2"):
        if cfg.get(k):
            th[k] = cfg[k]
    if cfg.get("duotone"):
        th["duo"] = cfg["duotone"]
    W = int(cfg.get("width", 1350))
    H = int(round(W * ASPECT))
    rng = np.random.default_rng(int(cfg.get("seed", 7)))

    gen = backgrounds.key_art if cfg.get("key_art") else backgrounds.GENERATORS[theme_name]
    arr = gen(W, H, rng, th, cfg)
    arr = _finish(arr, rng, float(cfg.get("grain", 1.0)))
    canvas = Image.fromarray((arr * 255).astype(np.uint8), "RGB").convert("RGBA")
    text_col = cfg.get("text_color") or th["text"]
    m = H * 0.028

    # ---- top: credit line, critic quotes, tagline
    y = m
    if cfg.get("top_line"):
        f = font("oswald", W * 0.019)
        im = render_text(str(cfg["top_line"]).upper(), f, _rgba(text_col, 230), 0.25)
        _paste_center(canvas, im, W / 2, y)
        y += im.height + H * 0.018
    if cfg.get("quotes"):
        row = quotes_row(cfg["quotes"][:3], th, W, text_col)
        _paste_center(canvas, row, W / 2, y)
        y += row.height + H * 0.022
    if cfg.get("tagline"):
        f = font(cfg.get("tagline_font") or th["tagline_font"], W * 0.03)
        for line in wrap_words(str(cfg["tagline"]).upper(), f, W * 0.8, 0.12):
            im = render_text(line, f, _rgba(text_col), 0.12, crop="cap")
            sh = glow(pad_image(im, 20), "#000000", 8, 1.5)
            _paste_center(canvas, sh, W / 2, y - 20)
            _paste_center(canvas, im, W / 2, y)
            y += im.height + W * 0.012
        y += H * 0.01
    laurels = cfg.get("laurels") or []
    if laurels:
        ims = [laurel(l, th, W, cfg.get("laurel_color") or text_col) for l in laurels[:3]]
        total = sum(i.width for i in ims) + W * 0.02 * (len(ims) - 1)
        x = W / 2 - total / 2
        for im in ims:
            canvas.alpha_composite(im, (int(x), int(y)))
            x += im.width + W * 0.02

    # ---- bottom, built upwards: footer, release line, billing block, title
    yb = H - m
    if cfg.get("fine_print"):
        f = font("oswald-light", W * 0.0115)
        for line in reversed(wrap_words(str(cfg["fine_print"]).upper(), f, W * 0.88, 0.08)):
            im = render_text(line, f, _rgba(text_col, 160), 0.08)
            _paste_center(canvas, im, W / 2, yb - im.height)
            yb -= im.height + W * 0.006
        yb -= H * 0.01
    footer_h = 0
    if cfg.get("rating"):
        rb = rating_box(cfg["rating"], th, W, text_col)
        canvas.alpha_composite(rb, (int(W * 0.06), int(yb - rb.height)))
        footer_h = rb.height
    right = [s for s in (cfg.get("hashtag"), cfg.get("url")) if s]
    if right:
        f = font("mono", W * 0.016)
        yy = yb
        for s in reversed(right):
            im = render_text(str(s), f, _rgba(text_col, 220), 0.0)
            yy -= im.height
            canvas.alpha_composite(im, (int(W * 0.94 - im.width), int(yy)))
            yy -= W * 0.008
        footer_h = max(footer_h, yb - yy)
    yb -=footer_h + (H * 0.02 if footer_h else 0)

    release = " · ".join(str(s) for s in (cfg.get("release"), cfg.get("venue")) if s)
    if release:
        f = font("bebas", W * 0.05)
        im = render_text(release.upper(), f, _rgba(th["accent"]), 0.08, crop="cap")
        if im.width > W * 0.9:
            im = im.resize((int(W * 0.9), im.height), Image.LANCZOS)
        _paste_center(canvas, im, W / 2, yb - im.height)
        yb -= im.height + H * 0.022

    bb = billing_block(cfg, th, W)
    _paste_center(canvas, bb, W / 2, yb - bb.height)
    yb -= bb.height + H * 0.03

    tb, pad = title_block(cfg, th, W)
    _paste_center(canvas, tb, W / 2, yb - tb.height + pad)

    return canvas.convert("RGB")


def save(img: Image.Image, path: str | Path, dpi: int = 150):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".pdf":
        img.save(path, "PDF", resolution=dpi)
    elif path.suffix.lower() in (".jpg", ".jpeg"):
        img.save(path, quality=93)
    else:
        img.save(path)
    return path
