"""Command line interface: `paperposter render|init|themes`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import ai_art
from .render import render, save
from .themes import THEMES

TEMPLATE = """\
# paperposter config. Every field except `title` is optional.
title: {title}
{abstract}tagline: "One model. Infinite context. No quadratic escape."
theme: {theme}            # {themes}
seed: 7                   # change for a different procedural background
# AI key art: describe the picture; the poster constraints are added for you.
# ai_art:
#   provider: openai        # openai | gemini | command
#   prompt: "a vast dark hall of glowing words, each linked to every other by threads of light"
#   # model: gpt-image-2    # default per provider; gemini default: gemini-3.1-flash-image
#   # api key: set $OPENAI_API_KEY / $GEMINI_API_KEY (or ai_art.api_key, never commit it)
# key_art: figure.png     # or use your own image (graded to the theme)
# key_art_grade: duotone  # duotone | mono | none
# rain_text: "S_t = S_(t-1)(I - b k k^T) + b v k^T"   # glyphs for the rain/blueprint themes

top_line: "From the lab that brought you <your last paper>"
quotes:
  - {{text: "A clear accept", source: "Reviewer 1", stars: 5}}
  - {{text: "I raised my score", source: "Reviewer 2", stars: 4}}
  - {{text: "The ablations are thorough", source: "Area Chair", stars: 4}}
laurels:
  - {{top: "Official Selection", main: "{venue}", bottom: ""}}

authors:
{authors}
studio: "Your University"
lab: "Your Lab"
credits:
  "directed by": "Your Advisor"
  "compute by": "Your Cluster"
  "music by": "The Loss Curve"

release: "{year}"
venue: "{venue}"
rating: {{grade: "R", text: "Rated R for relentless rigor and strong regularization"}}
url: "{url}"
hashtag: "#{hashtag}"
# fine_print: "(c) {year} The Authors"
"""


def _load(path):
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    base = Path(path).resolve().parent
    if cfg.get("key_art") and not Path(cfg["key_art"]).is_absolute():
        cfg["key_art"] = str(base / cfg["key_art"])
    if "title" not in cfg:
        sys.exit("config needs at least a `title`")
    return cfg, base


def _with_ai_art(cfg, base, variant=0, force=False):
    """If the config asks for AI key art (and no image is pinned), generate or reuse it."""
    if cfg.get("key_art") or not ai_art.enabled(cfg):
        return cfg
    ai_art.warn_if_key_in_file(cfg)
    try:
        path = ai_art.generate(cfg, base / ".paperposter", variant=variant, force=force)
    except Exception as e:
        sys.exit(f"key art generation failed: {e}")
    cfg = dict(cfg, key_art=str(path))
    cfg.setdefault("key_art_grade", "tint")
    return cfg


def _cmd_render(a):
    cfg, base = _load(a.config)
    for k in ("theme", "seed", "width"):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    out = a.output or str(Path(a.config).with_suffix(".png"))
    themes = list(THEMES) if a.all_themes else [cfg.get("theme", "noir")]
    for t in themes:
        cfg["theme"] = t
        path = out if not a.all_themes else str(Path(out).with_name(f"{Path(out).stem}-{t}{Path(out).suffix}"))
        save(render(_with_ai_art(cfg, base, force=a.regenerate)), path, dpi=a.dpi)
        print(f"wrote {path}")


def _cmd_art(a):
    cfg, base = _load(a.config)
    if a.theme:
        cfg["theme"] = a.theme
    if not ai_art.enabled(cfg):
        sys.exit("add an `ai_art:` block (or `key_art_prompt:`) to the config first")
    cfg.pop("key_art", None)
    if a.dry_run:
        print(ai_art.build_prompt(cfg))
        return
    stem = Path(a.config).with_suffix("")
    for v in range(a.n):
        c = _with_ai_art(cfg, base, variant=v, force=a.regenerate)
        out = f"{stem}-art{v + 1}.png"
        save(render(c), out)
        print(f"  preview {out}   (key art: {Path(c['key_art']).relative_to(base)})")
    print("re-renders reuse the cached art. To lock in a variant, set `key_art:` to its file.")


def _cmd_init(a):
    info = {"title": "My Paper", "authors": ["First Author", "Second Author"],
            "url": "arxiv.org/abs/xxxx.xxxxx", "year": "2026"}
    if a.arxiv:
        from .arxiv import fetch
        try:
            info = fetch(a.arxiv)
        except Exception as e:  # network errors, bad ids
            sys.exit(f"could not fetch {a.arxiv} from arXiv: {e}")
        info["url"] = info["url"].replace("http://", "").replace("https://", "")
    title = info["title"].split(":")[0].strip()
    text = TEMPLATE.format(
        title=yaml.safe_dump(title, default_style='"').strip(),
        theme=a.theme, themes=" | ".join(THEMES),
        authors="\n".join(f"  - {yaml.safe_dump(n, default_style=chr(34)).strip()}" for n in info["authors"][:8]),
        abstract=("abstract: " + yaml.safe_dump(info["abstract"], default_style='"', width=10**6).strip() + "\n")
        if info.get("abstract") else "",
        venue=a.venue, year=info.get("year") or "2026", url=info["url"],
        hashtag="".join(ch for ch in title.title() if ch.isalnum()),
    )
    out = Path(a.output)
    if out.exists() and not a.force:
        sys.exit(f"{out} exists (use --force to overwrite)")
    out.write_text(text)
    print(f"wrote {out}  ->  now run: paperposter render {out}")


def _cmd_themes(_):
    for k, v in THEMES.items():
        print(f"{k:10s} {v['description']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="paperposter", description="Movie-style posters for research papers.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render a poster from a YAML config")
    r.add_argument("config")
    r.add_argument("-o", "--output", help="output .png / .jpg / .pdf (default: next to config)")
    r.add_argument("--theme", choices=list(THEMES))
    r.add_argument("--seed", type=int)
    r.add_argument("--width", type=int, help="pixel width (height follows the 27x40 one-sheet ratio)")
    r.add_argument("--dpi", type=int, default=150, help="PDF resolution")
    r.add_argument("--all-themes", action="store_true", help="render one poster per theme")
    r.add_argument("--regenerate", action="store_true", help="ignore cached AI key art")
    r.set_defaults(fn=_cmd_render)

    g = sub.add_parser("art", help="generate AI key art variants and preview each as a poster")
    g.add_argument("config")
    g.add_argument("-n", type=int, default=1, help="number of variants")
    g.add_argument("--theme", choices=list(THEMES))
    g.add_argument("--dry-run", action="store_true", help="print the full image prompt, call nothing")
    g.add_argument("--regenerate", action="store_true", help="ignore cached images")
    g.set_defaults(fn=_cmd_art)

    i = sub.add_parser("init", help="write a starter config (optionally from arXiv)")
    i.add_argument("--arxiv", help="arXiv id or URL to pull title and authors from")
    i.add_argument("--theme", default="noir", choices=list(THEMES))
    i.add_argument("--venue", default="NeurIPS 2026")
    i.add_argument("-o", "--output", default="poster.yaml")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=_cmd_init)

    t = sub.add_parser("themes", help="list themes")
    t.set_defaults(fn=_cmd_themes)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
