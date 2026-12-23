"""Load, clean and de-duplicate the two public datasets.

Label convention everywhere in this package: 1 = fake, 0 = real.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

FAKENEWSNET_URL = "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/{name}.csv"
FAKENEWSNET_FILES = ("politifact_fake", "politifact_real", "gossipcop_fake", "gossipcop_real")

# Text that identifies the *source* of an article instead of its content.
_DATELINE = re.compile(r"^.{0,120}?\(Reuters\)\s*-\s*", re.DOTALL)
_SOURCE_MARKERS = re.compile(
    r"reuters|https?://\S+|pic\.twitter\S*|@\w+|featured image.*$|getty images?"
    r"|21st century wire|\[\s*(?:video|images?|watch|tweets?)\s*\]"
    r"|\(\s*(?:video|images?|tweets?)\s*\)",
    re.IGNORECASE,
)
_NON_WORD = re.compile(r"\W+")
_ARCHIVED = re.compile(r"web\.archive\.org/(?:web|save)/(?:\d+\w*/)?(.+)", re.IGNORECASE)
_TWO_PART_SUFFIXES = {"co.uk", "com.au", "co.in", "co.za", "org.uk", "co.nz", "com.co"}


def strip_source_markers(text: str) -> str:
    """Remove datelines, outlet names and formatting tags that give the label away."""
    text = _DATELINE.sub("", text)
    return re.sub(r"\s+", " ", _SOURCE_MARKERS.sub(" ", text)).strip()


def dedup_key(text: str) -> str:
    """Case- and punctuation-insensitive key used to find repeated texts."""
    return _NON_WORD.sub(" ", text.lower()).strip()


def publisher(url: str | None) -> str:
    """Registered domain of a news URL, looking through Internet Archive links."""
    if not isinstance(url, str) or not url.strip():
        return ""
    url = url.strip()
    archived = _ARCHIVED.search(url)
    if archived:
        url = archived.group(1)
    if "//" not in url:
        url = "//" + url
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    parts = [p for p in host.split(".") if p]
    if len(parts) < 2:
        return ""
    keep = 3 if ".".join(parts[-2:]) in _TWO_PART_SUFFIXES else 2
    return ".".join(parts[-keep:])


def drop_duplicates(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Keep one row per distinct text; drop texts that appear with both labels."""
    key = df[column].map(dedup_key)
    conflicting = df["label"].groupby(key).transform("nunique") > 1
    return df[(key != "") & ~key.duplicated() & ~conflicting].reset_index(drop=True)


def load_isot(folder: Path) -> pd.DataFrame:
    """Kaggle 'Fake and Real News' (ISOT): full articles. Every real one is from Reuters."""
    fake = pd.read_csv(folder / "Fake.csv").assign(label=1)
    real = pd.read_csv(folder / "True.csv").assign(label=0)
    df = pd.concat([fake, real], ignore_index=True)
    df["title"] = df["title"].fillna("").str.strip()
    df["text"] = df["text"].fillna("").str.strip()
    return df[["title", "text", "subject", "label"]]


def load_fakenewsnet(folder: Path) -> pd.DataFrame:
    """FakeNewsNet headlines, labelled by PolitiFact and GossipCop fact-checkers."""
    frames = []
    for name in FAKENEWSNET_FILES:
        source, kind = name.split("_")
        frame = pd.read_csv(folder / f"{name}.csv", usecols=["news_url", "title"])
        frames.append(frame.assign(source=source, label=int(kind == "fake")))
    df = pd.concat(frames, ignore_index=True).dropna(subset=["title"])
    df["publisher"] = df["news_url"].map(publisher)
    df["title"] = df["title"].map(strip_source_markers)
    return drop_duplicates(df, "title")[["title", "publisher", "source", "label"]]


def download_fakenewsnet(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in FAKENEWSNET_FILES:
        path = folder / f"{name}.csv"
        if not path.exists():
            with urllib.request.urlopen(FAKENEWSNET_URL.format(name=name), timeout=60) as r:  # noqa: S310
                path.write_bytes(r.read())
        paths.append(path)
    return paths
