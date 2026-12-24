"""Build a searchable archive of published fact checks.

Fact-checkers mark up their articles with ClaimReview, and Data Commons publishes them as one free
feed (datacommons.org/factcheck). Anyone can add ClaimReview to a page, so the feed also holds spam.
Only publishers listed in `publishers.json` are kept.
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from datetime import date
from importlib.resources import files
from urllib.parse import urlsplit

FEED = "https://storage.googleapis.com/datacommons-feeds/factcheck/latest/data.json"
VERDICTS = ("false", "misleading", "true", "other")

# Every publisher words ratings in its own way. The first rule that fits wins, so the order matters:
# "partly false" is misleading, not false. Anything unclear becomes "other".
RULES = [
    (
        "misleading",
        r"half[- ]true|partl?y|partial|mislead|mixture|mixed|missing context|needs context"
        r"|lacks? context|out of context|without context|cherry|exaggerat|distort"
        r"|(one|two) pinocchio|spins|mostly (true|correct)|more context|(whole|full) story",
    ),
    (
        "false",
        r"\bfalse|\bfake|pants on fire|incorrect|inaccurate|wrong|untrue|not (true|legit)|hoax"
        r"|altered|edited|manipulat|fabricat|doctored|morphed|digitally|ai[- ]generated|deepfake"
        r"|scam|satire|unproven|baseless|no (evidence|basis)|lacks evidence|unsupported"
        r"|(three|four) pinocchio|\bold\b|unrelated|debunk|hindi totoo",
    ),
    ("true", r"^\W*(true|correct|accurate|verified|fact|real|legit|geppetto)\b"),
]


def verdict_of(rating: str | None) -> str:
    text = (rating or "").lower()
    for verdict, pattern in RULES:
        if re.search(pattern, text):
            return verdict
    return "other"


def tidy(text: str | None) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(text or ""))
    return re.sub(r"\s+", " ", text).strip().strip("\"'“”‘’ ")


def is_english(text: str) -> bool:
    plain = sum(c.isascii() or c in "‘’“”–—…₹£€éñ" for c in text) / max(len(text), 1)
    common = re.findall(
        r"\b(the|is|are|was|were|of|in|to|and|a|an|has|have|for|on|with|by|from|will|this|that|not)\b",
        text.lower(),
    )
    words = len(text.split())
    return plain > 0.97 and len(common) >= max(1, words // 10)


def load_publishers() -> dict[str, str]:
    """Web domain -> name to show."""
    return json.loads(files("fakenews").joinpath("data_files/publishers.json").read_text())


def publisher_of(url: str, publishers: dict[str, str]) -> str | None:
    host = (urlsplit(url).hostname or "").removeprefix("www.")
    while host:
        if host in publishers:
            return publishers[host]
        host = host.partition(".")[2]
    return None


def day(text: str | None) -> str:
    try:
        parsed = date.fromisoformat((text or "")[:10])
    except ValueError:
        return ""
    return parsed.isoformat() if 1995 <= parsed.year <= date.today().year else ""


def read_feed(feed: dict, publishers: dict[str, str]) -> tuple[list[dict], Counter]:
    """(fact checks, why others were left out)."""
    kept, dropped, seen = [], Counter(), set()
    for element in feed["dataFeedElement"]:
        for item in element.get("item") or []:
            claim, url = tidy(item.get("claimReviewed")), item.get("url") or ""
            web = url.startswith(("https://", "http://"))
            name = publisher_of(url, publishers) if web else None
            key = (claim.lower(), url)
            if name is None:
                dropped["unknown publisher"] += 1
            elif not 15 <= len(claim) <= 600:
                dropped["claim too short or long"] += 1
            elif not is_english(claim):
                dropped["not English"] += 1
            elif key in seen:
                dropped["repeated"] += 1
            else:
                seen.add(key)
                rating = tidy((item.get("reviewRating") or {}).get("alternateName"))
                kept.append(
                    {
                        "claim": claim,
                        "rating": rating[:120],
                        "verdict": verdict_of(rating),
                        "publisher": name,
                        "url": url,
                        "date": day(item.get("datePublished")),
                    }
                )
    return kept, dropped
