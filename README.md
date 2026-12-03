# paperposter 🎬

**Turn your research paper into a movie poster.**

Describe the paper in a short YAML file and `paperposter` renders a one-sheet with key art, a glowing title, festival laurels, critic stars, a billing block and a rating box.

**Why?** A paper announcement on social media is usually a title screenshot and a wall of text, and it scrolls past. A movie poster makes people stop, laugh and share, which gets the paper in front of more readers.

<p align="center"><img src="docs/hero.jpg" width="420" alt="Attention Is All You Need poster"></p>

## Gallery

The same config in all six themes (`--all-themes`): `rain`, `neon`, `noir` / `space`, `blueprint`, `ember`.

![gallery](docs/gallery.jpg)

## Install

```bash
pip install git+https://github.com/teeann/paperposter
```

Pure Python (Pillow, NumPy, PyYAML) with bundled fonts. No GPU, API key or browser needed unless you want AI key art.

## Usage

```bash
paperposter init --arxiv 1706.03762           # starter poster.yaml from arXiv (or plain `init`)
paperposter render poster.yaml                # -> poster.png
paperposter render poster.yaml -o poster.pdf --dpi 300
paperposter render poster.yaml --all-themes   # one PNG per theme
```

For every config option, see the commented [`examples/attention.yaml`](examples/attention.yaml).

## AI key art

Add an `ai_art` block (`provider: openai | gemini | command` plus a `prompt` describing the picture) and set `OPENAI_API_KEY` or `GEMINI_API_KEY`. paperposter adds the poster constraints (2:3 framing, no text, dark space for the title) to your prompt.

```bash
paperposter art poster.yaml --dry-run         # print the full prompt, call nothing
paperposter art poster.yaml -n 4              # 4 variants -> poster-art1..4.png
paperposter render poster.yaml --regenerate   # ignore the cache
```

Images are cached in `.paperposter/` next to the config, so re-rendering is free. To pin a variant, set `key_art: .paperposter/art-XXXX.png`. `provider: command` runs any local generator, e.g. `command: "python my_sd.py {prompt_file} {out}"`. Keep API keys in environment variables, not in the config.

## Python API

```python
from paperposter import render, save
save(render({"title": "Attention Spans", "theme": "neon"}), "poster.pdf")
```

## Development

```bash
pip install -e ".[test]" && pytest
```

## License

Code is MIT. Bundled fonts are under the SIL Open Font License; see `paperposter/fonts/`. The rating box is a generic parody, not affiliated with any ratings board.

---

<sub>This is a just-for-fun project, so please don't take it too seriously. The example poster is an affectionate parody of *Attention Is All You Need* (Vaswani et al., 2017), and its quotes and credits are made up.</sub>
