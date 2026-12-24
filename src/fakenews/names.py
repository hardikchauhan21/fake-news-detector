"""Find people's names in a headline and swap them, to test and reduce name bias.

A headline should not look fake because of who is in it. Detection is simple on purpose: a known
first name followed by a capitalised word that is not an ordinary headline word.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

_WORD = r"[A-Z][a-zA-Z]+(?:[-’'][A-Z][a-zA-Z]+)?"
_CANDIDATE = re.compile(rf"\b({_WORD}) ({_WORD})")
# Words that follow a first name in title-case headlines without being a surname.
_NOT_SURNAMES = frozenset(
    """
    and is in on at the to for of with has had says said was will are not after before over
    from by as gets got goes just reveals shares opens talks looks wears makes takes gives
    steps shows posts spotted admits claims denies breaks wants thinks calls joins wins dies
    celebrates slams responds confirms explains hits finally still really did does could would
    should may might can his her their be been being dating pregnant engaged married split
    splits divorce baby day season show news star party
    """.split()  # noqa: SIM905
)


@lru_cache(maxsize=1)
def first_names() -> frozenset[str]:
    path = Path(__file__).parent / "data_files" / "first_names.txt"
    return frozenset(path.read_text(encoding="utf-8").split())


def find_names(text: str) -> list[str]:
    """Full names in order of appearance, such as ["Brad Pitt", "Angelina Jolie"]."""
    out, start = [], 0
    while match := _CANDIDATE.search(text, start):
        first, last = match.groups()
        if first in first_names() and last.lower() not in _NOT_SURNAMES:
            out.append(match.group(0))
            start = match.end()
        else:
            start = match.end(1)
    return list(dict.fromkeys(out))


def name_pool(texts, min_count: int = 3) -> list[str]:
    """Names to swap in, without pairs whose second word also appears in lower case."""
    ordinary = {w for t in texts for w in re.findall(r"\b[a-z]+\b", t)}
    counts = Counter(n for t in texts for n in find_names(t))
    common = (n for n, c in counts.items() if c >= min_count)
    return sorted(n for n in common if n.split()[1].lower() not in ordinary)


def swap_names(text: str, pool: list[str], rng: np.random.Generator) -> str:
    """Replace each full name, and later mentions of the surname, with one from the pool."""
    for name in find_names(text):
        new = pool[int(rng.integers(len(pool)))]
        text = text.replace(name, new)
        text = re.sub(rf"\b{re.escape(name.split()[1])}\b", new.split()[1], text)
    return text


def hide_names(text: str) -> str:
    """Replace every full name, and later mentions of the surname, with "person"."""
    for name in find_names(text):
        text = text.replace(name, "person").replace(name.split()[1], "person")
    return text
