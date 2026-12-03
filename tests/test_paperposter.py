import numpy as np
import pytest
import yaml
from PIL import Image

from paperposter import THEMES, render, save
from paperposter.arxiv import parse_feed, parse_id
from paperposter.cli import main

MINIMAL = {"title": "Attention Spans", "authors": ["A. Author", "B. Author"], "width": 400}


@pytest.mark.parametrize("theme", list(THEMES))
def test_every_theme_renders(theme):
    img = render({**MINIMAL, "theme": theme})
    assert img.size == (400, round(400 * 40 / 27))
    assert np.asarray(img).std() > 5  # not a blank canvas


def test_full_config_renders(tmp_path):
    cfg = {
        **MINIMAL, "tagline": "It remembers.", "top_line": "From the makers of X",
        "quotes": [{"text": "Wow", "source": "R2", "stars": 4}, "Plain string quote"],
        "laurels": [{"main": "ICML 2026"}, "NeurIPS"], "studio": "Uni", "lab": "Lab",
        "credits": {"music by": ["Adam", "AdamW"]}, "release": "2026", "venue": "ICLR",
        "rating": {"grade": "PG", "text": "for mild overfitting"}, "url": "arxiv.org/abs/1",
        "hashtag": "#x", "fine_print": "small print", "title": "A Very Long Title For A Paper",
    }
    for ext in ("png", "pdf", "jpg"):
        p = save(render(cfg), tmp_path / f"p.{ext}")
        assert p.stat().st_size > 1000


def test_key_art(tmp_path):
    art = tmp_path / "art.png"
    Image.fromarray((np.random.default_rng(0).random((300, 200, 3)) * 255).astype("uint8")).save(art)
    for grade in ("duotone", "mono", "none"):
        render({**MINIMAL, "key_art": str(art), "key_art_grade": grade})


def test_seed_is_deterministic():
    a = np.asarray(render({**MINIMAL, "theme": "space", "seed": 3}))
    b = np.asarray(render({**MINIMAL, "theme": "space", "seed": 3}))
    assert (a == b).all()


def test_unknown_theme():
    with pytest.raises(ValueError):
        render({**MINIMAL, "theme": "romcom"})


def test_cli_init_and_render(tmp_path):
    cfg = tmp_path / "poster.yaml"
    main(["init", "-o", str(cfg)])
    data = yaml.safe_load(cfg.read_text())
    assert data["title"] and data["theme"] == "noir"
    out = tmp_path / "out.png"
    main(["render", str(cfg), "-o", str(out), "--width", "300"])
    assert out.exists()


FEED = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/1706.03762v7</id><published>2017-06-12T17:57:34Z</published>
<title>Attention Is All
  You Need</title><summary> We propose a new architecture. </summary>
<author><name>Ashish Vaswani</name></author><author><name>Noam Shazeer</name></author>
</entry></feed>"""


def test_arxiv_parsing():
    assert parse_id("https://arxiv.org/abs/1706.03762v7") == "1706.03762"
    info = parse_feed(FEED)
    assert info["title"] == "Attention Is All You Need"
    assert info["authors"] == ["Ashish Vaswani", "Noam Shazeer"]
    assert info["year"] == "2017"


# ----------------------------------------------------------------- AI key art

import base64 as _b64
import io as _io
import json as _json
import sys as _sys

from paperposter import ai_art


def _png_bytes():
    buf = _io.BytesIO()
    Image.new("RGB", (64, 96), (200, 30, 90)).save(buf, "PNG")
    return buf.getvalue()


def test_prompt_carries_poster_constraints():
    cfg = {"title": "Attention Is All You Need", "tagline": "No recurrence.", "theme": "neon",
           "abstract": "We propose the Transformer.", "ai_art": {"prompt": "a hall of glowing words"}}
    p = ai_art.build_prompt(cfg)
    assert "a hall of glowing words" in p and "NO text" in p and "2:3" in p
    assert "synthwave" in p and "#ff3d9a" in p and "Transformer" in p
    # without a prompt it falls back to the tagline
    assert "It remembers." in ai_art.build_prompt({"title": "X", "tagline": "It remembers.", "key_art_prompt": None,
                                                    "ai_art": {"provider": "openai"}})


class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return _json.dumps(self.payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_openai_request(monkeypatch, tmp_path):
    seen = {}

    def fake(req, timeout=None):
        seen["url"], seen["auth"] = req.full_url, req.get_header("Authorization")
        seen["body"] = _json.loads(req.data)
        return _Resp({"data": [{"b64_json": _b64.b64encode(_png_bytes()).decode()}]})

    monkeypatch.setattr(ai_art.urllib.request, "urlopen", fake)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = {"title": "T", "ai_art": {"provider": "openai", "prompt": "a tape"}}
    p = ai_art.generate(cfg, tmp_path, log=lambda *_: None)
    assert seen["url"].endswith("/images/generations") and seen["auth"] == "Bearer sk-test"
    assert seen["body"]["size"] == "1024x1536" and seen["body"]["model"] == "gpt-image-2"
    assert Image.open(p).size == (64, 96)
    # cached: a second call must not hit the network
    monkeypatch.setattr(ai_art.urllib.request, "urlopen", lambda *a, **k: 1 / 0)
    assert ai_art.generate(cfg, tmp_path, log=lambda *_: None) == p


def test_gemini_request(monkeypatch, tmp_path):
    seen = {}

    def fake(req, timeout=None):
        seen["url"], seen["key"] = req.full_url, req.get_header("X-goog-api-key")
        seen["body"] = _json.loads(req.data)
        part = {"inlineData": {"mimeType": "image/png", "data": _b64.b64encode(_png_bytes()).decode()}}
        return _Resp({"candidates": [{"content": {"parts": [{"text": "here"}, part]}}]})

    monkeypatch.setattr(ai_art.urllib.request, "urlopen", fake)
    cfg = {"title": "T", "ai_art": {"provider": "gemini", "prompt": "x", "api_key": "g-test"}}
    p = ai_art.generate(cfg, tmp_path, log=lambda *_: None)
    assert ":generateContent" in seen["url"] and "gemini-3.1-flash-image" in seen["url"]
    assert seen["key"] == "g-test"
    assert seen["body"]["generationConfig"]["imageConfig"]["aspectRatio"] == "2:3"
    assert p.exists()


def test_missing_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        ai_art.generate({"title": "T", "key_art_prompt": "x"}, tmp_path, log=lambda *_: None)


def test_command_provider_end_to_end(tmp_path):
    gen = tmp_path / "gen.py"
    gen.write_text(
        "import sys\nfrom PIL import Image\n"
        "open(sys.argv[3], 'a').write('x')\n"
        "assert 'NO text' in open(sys.argv[1]).read()\n"
        "Image.new('RGB', (200, 300), (10, 200, 120)).save(sys.argv[2])\n")
    calls = tmp_path / "calls.txt"
    cfg = tmp_path / "poster.yaml"
    cfg.write_text(yaml.safe_dump({
        "title": "Tape", "theme": "rain", "width": 300,
        "ai_art": {"provider": "command",
                   "command": f"{_sys.executable} {gen} {{prompt_file}} {{out}} {calls}",
                   "prompt": "an endless tape"}}))
    main(["render", str(cfg), "-o", str(tmp_path / "a.png")])
    main(["render", str(cfg), "-o", str(tmp_path / "b.png")])
    assert calls.read_text() == "x"  # second render reused the cache
    assert list((tmp_path / ".paperposter").glob("art-*.png"))
    main(["art", str(cfg), "-n", "2"])
    assert calls.read_text() == "xx"  # variant 1 cached, variant 2 new
    assert (tmp_path / "poster-art2.png").exists()
