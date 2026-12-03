"""Generate poster key art with an image model.

The user only describes the picture. Everything a poster needs from the image
(portrait framing, no text, empty space where the title and credits go, the
theme's palette and genre) is added here, so it never has to be re-explained.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .themes import THEMES

DEFAULT_MODELS = {"openai": "gpt-image-2", "gemini": "gemini-3.1-flash-image"}
KEY_ENV = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}

STYLE = {
    "noir": "black-and-white film-noir cinematography, hard spotlight cutting through venetian-blind "
            "shadows, wet streets, cigarette-smoke haze, deep crushed blacks, one restrained red accent",
    "neon": "1980s synthwave / retro sci-fi, magenta and cyan neon glow, sunset gradient sky, chrome "
            "reflections, glowing horizon, airbrushed retro-futurism",
    "rain": "dark cyber-thriller look, everything lit by cascading green light, monochrome green and black, "
            "digital particles, server-room atmosphere, high contrast",
    "space": "epic hard sci-fi space opera, vast scale, nebula clouds, planetary horizon with rim light, deep "
             "blues with warm orange highlights, IMAX-grade cinematography",
    "blueprint": "technical precision, cyanotype / blueprint aesthetic, deep navy with pale blue line light, "
                 "engineering elegance, clean geometric forms, subtle paper texture",
    "ember": "summer-blockbuster epic, fire, embers and sparks, molten gold and deep orange against black, "
             "heroic low-angle lighting, volumetric smoke",
}

LAYOUT_RULES = """\
Composition rules (this image is the background of a movie one-sheet; typography is added later):
- Vertical 2:3 portrait framing, full bleed, cinematic, one bold focal subject.
- Place the focal subject in the upper-middle of the frame (roughly 20%-60% from the top).
- Keep the top 15% calm and dark: sky, shadow or atmosphere only.
- Keep the bottom 40% dark and low-detail (ground, fog, shadow, gradient). Titles and credits go there.
- Absolutely NO text of any kind: no letters, words, numbers, equations, logos, watermarks, signatures,
  captions, labels, UI elements or poster borders.
- Render a visual metaphor, not a scientific figure: no charts, plots, diagrams or whiteboards.
- Dramatic lighting, rich contrast, subtle film grain, painterly-photoreal finish."""


def _conf(cfg: dict) -> dict:
    """Normalize the `ai_art` block (also accepts top-level shortcuts)."""
    a = cfg.get("ai_art")
    a = {"prompt": a} if isinstance(a, str) else dict(a or {})
    if cfg.get("key_art_prompt") and not a.get("prompt"):
        a["prompt"] = cfg["key_art_prompt"]
    if cfg.get("api_key") and not a.get("api_key"):
        a["api_key"] = cfg["api_key"]
    a.setdefault("provider", "openai")
    a.setdefault("model", DEFAULT_MODELS.get(a["provider"]))
    return a


def enabled(cfg: dict) -> bool:
    return bool(cfg.get("ai_art") or cfg.get("key_art_prompt"))


def build_prompt(cfg: dict) -> str:
    a = _conf(cfg)
    theme = cfg.get("theme", "noir")
    th = THEMES.get(theme, THEMES["noir"])
    subject = a.get("prompt") or (
        f"an evocative, mysterious scene that visually embodies the idea: "
        f"{cfg.get('tagline') or cfg.get('title')}")
    style = a.get("style") or STYLE.get(theme, "")
    palette = ", ".join(dict.fromkeys([th["accent"], th["accent2"], *th["duo"]]))
    parts = [
        f"Key art for a movie poster. Scene: {subject}.",
        f"Visual style: {style}.",
        f"Color palette built around {palette}.",
        LAYOUT_RULES,
    ]
    context = [cfg.get("title") and f"title '{cfg['title']}'",
               cfg.get("tagline") and f"tagline '{cfg['tagline']}'"]
    context = [c for c in context if c]
    if cfg.get("abstract"):
        context.append("premise: " + " ".join(str(cfg["abstract"]).split())[:600].rstrip(". "))
    if context and a.get("use_paper_context", True):
        parts.append("Background for mood and symbolism only (do NOT write any of it in the image): "
                     "the film is based on a research paper with " + "; ".join(context) + ".")
    if a.get("extra"):
        parts.append(str(a["extra"]))
    return "\n\n".join(parts)


def _api_key(a: dict) -> str:
    key = a.get("api_key") or os.environ.get(a.get("api_key_env") or KEY_ENV.get(a["provider"], ""))
    if not key:
        env = a.get("api_key_env") or KEY_ENV.get(a["provider"], "API_KEY")
        raise RuntimeError(f"no API key for {a['provider']}: set ${env} or ai_art.api_key")
    return key


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:800]
        raise RuntimeError(f"{url} returned HTTP {e.code}: {detail}") from None


def _openai(prompt: str, a: dict) -> bytes:
    body = {"model": a["model"], "prompt": prompt, "n": 1, "size": a.get("size", "1024x1536")}
    if a.get("quality"):
        body["quality"] = a["quality"]
    base = a.get("base_url", "https://api.openai.com/v1").rstrip("/")
    out = _post(f"{base}/images/generations", body,
                {"Authorization": f"Bearer {_api_key(a)}"}, a.get("timeout", 300))
    data = (out.get("data") or [{}])[0]
    if data.get("b64_json"):
        return base64.b64decode(data["b64_json"])
    if data.get("url"):
        with urllib.request.urlopen(data["url"], timeout=120) as r:
            return r.read()
    raise RuntimeError(f"no image in OpenAI response: {str(out)[:300]}")


def _gemini(prompt: str, a: dict) -> bytes:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"],
                                 "imageConfig": {"aspectRatio": a.get("aspect_ratio", "2:3")}}}
    base = a.get("base_url", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    out = _post(f"{base}/models/{a['model']}:generateContent", body,
                {"x-goog-api-key": _api_key(a)}, a.get("timeout", 300))
    for cand in out.get("candidates", []):
        for part in (cand.get("content") or {}).get("parts", []):
            blob = part.get("inlineData") or part.get("inline_data")
            if blob and blob.get("data"):
                return base64.b64decode(blob["data"])
    reason = (out.get("promptFeedback") or {}).get("blockReason") or str(out)[:300]
    raise RuntimeError(f"no image in Gemini response: {reason}")


def _command(prompt: str, a: dict, out_path: Path) -> bytes:
    """Any local generator (ComfyUI script, diffusers, ...). Placeholders: {prompt} {prompt_file} {out}."""
    pf = out_path.with_suffix(".prompt.txt")
    pf.write_text(prompt)
    cmd = a["command"].format(prompt=shlex.quote(prompt), prompt_file=shlex.quote(str(pf)),
                              out=shlex.quote(str(out_path)))
    subprocess.run(cmd, shell=True, check=True)
    if not out_path.exists():
        raise RuntimeError(f"command finished but did not write {out_path}")
    return out_path.read_bytes()


PROVIDERS = {"openai": _openai, "gemini": _gemini}


def cache_path(cfg: dict, cache_dir: Path, variant: int = 0) -> Path:
    a = _conf(cfg)
    key = json.dumps([build_prompt(cfg), a["provider"], a.get("model"), a.get("size"),
                      a.get("quality"), a.get("command"), variant])
    return cache_dir / f"art-{hashlib.sha256(key.encode()).hexdigest()[:12]}.png"


def generate(cfg: dict, cache_dir: str | Path, variant: int = 0, force: bool = False,
             log=print) -> Path:
    """Return a path to key art for this config, generating it only if not cached."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_path(cfg, cache_dir, variant)
    if out.exists() and not force:
        return out
    a = _conf(cfg)
    if a["provider"] in PROVIDERS:
        _api_key(a)  # fail fast, before announcing anything
    prompt = build_prompt(cfg)
    if variant:
        prompt += f"\n\n(Variation #{variant + 1}: explore a different camera angle and composition.)"
    log(f"generating key art with {a['provider']}"
        f"{' / ' + a['model'] if a.get('model') and a['provider'] != 'command' else ''} ...")
    if a["provider"] == "command":
        img = _command(prompt, a, out)
    elif a["provider"] in PROVIDERS:
        img = PROVIDERS[a["provider"]](prompt, a)
    else:
        raise ValueError(f"unknown ai_art.provider {a['provider']!r} (openai | gemini | command)")
    out.write_bytes(img)
    out.with_suffix(".prompt.txt").write_text(prompt)
    log(f"saved {out}")
    return out


def warn_if_key_in_file(cfg: dict):
    if _conf(cfg).get("api_key"):
        print("warning: api_key is stored in the config file; prefer an environment variable "
              "and never commit the file", file=sys.stderr)
