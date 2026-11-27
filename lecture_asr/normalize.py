"""Text normalization used before computing WER and term recall.

Both the reference and the hypothesis go through the same function, so the
metric measures recognition errors and not formatting differences.
"""

import re
import unicodedata

# Hebrew points and cantillation marks (niqqud), U+0591..U+05C7.
_NIQQUD = re.compile(r"[֑-ׇ]")
# Anything that is not a letter, a digit or whitespace becomes a space.
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")
# A Hebrew prefix letter glued to a Latin word ("הstack") -> "ה stack".
_HE_LATIN = re.compile(r"([א-ת])([a-z])")


def normalize(text: str) -> str:
    """Return a canonical form of a transcript line.

    - Unicode NFC
    - remove niqqud
    - lowercase Latin letters (Hebrew has no case)
    - punctuation -> space, underscores kept out
    - collapse whitespace
    """
    text = unicodedata.normalize("NFC", text)
    text = _NIQQUD.sub("", text)
    text = text.lower()
    text = _NON_WORD.sub(" ", text).replace("_", " ")
    text = _HE_LATIN.sub(r"\1 \2", text)
    return _SPACES.sub(" ", text).strip()


def tokens(text: str) -> list[str]:
    """Normalize and split into words."""
    norm = normalize(text)
    return norm.split(" ") if norm else []
