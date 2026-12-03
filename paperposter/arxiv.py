"""Pull title/authors from the arXiv API to bootstrap a poster config."""
from __future__ import annotations

import re
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}


def parse_id(s: str) -> str:
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", s) or re.search(r"([a-z\-]+(\.[A-Z]{2})?/\d{7})", s)
    if not m:
        raise ValueError(f"could not find an arXiv id in {s!r}")
    return m.group(1)


def parse_feed(xml_text: str) -> dict:
    root = ET.fromstring(xml_text)
    entry = root.find("a:entry", NS)
    if entry is None or entry.find("a:title", NS) is None:
        raise ValueError("arXiv returned no entry for that id")
    title = " ".join(entry.find("a:title", NS).text.split())
    authors = [a.find("a:name", NS).text.strip() for a in entry.findall("a:author", NS)]
    abstract = " ".join((entry.find("a:summary", NS).text or "").split())
    link = entry.find("a:id", NS).text.strip()
    published = (entry.find("a:published", NS).text or "")[:4]
    return {"title": title, "authors": authors, "abstract": abstract, "url": link, "year": published}


def fetch(arxiv_id: str, timeout: float = 20) -> dict:
    aid = parse_id(arxiv_id)
    url = f"https://export.arxiv.org/api/query?id_list={aid}"
    req = urllib.request.Request(url, headers={"User-Agent": "paperposter"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return parse_feed(r.read().decode("utf-8"))
