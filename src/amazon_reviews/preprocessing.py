"""Text preprocessing helpers."""

from __future__ import annotations

import re
from typing import Iterable, List

_TOKEN_PATTERN = re.compile(r"[a-z']+")


def tokenize(text: str) -> List[str]:
    """Tokenise ``text`` using a light-weight regex based approach.

    The dataset already ships with lowercase, punctuation-stripped reviews, yet
    we keep the function defensively to support running the model on arbitrary
    user input.
    """

    lowered = text.lower()
    return _TOKEN_PATTERN.findall(lowered)


def tokenise_batch(texts: Iterable[str]) -> Iterable[List[str]]:
    """Yield tokenised versions of the provided ``texts``."""

    for text in texts:
        yield tokenize(text)
