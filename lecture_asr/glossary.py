"""Course glossary: prompt biasing and post-correction of technical terms.

Glossary CSV columns:
    term      - the canonical form we want in the transcript, e.g. "hash table"
    variants  - known misrecognitions separated by "|", e.g. "האש טייבל|הש טייבל"
"""

import csv
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .normalize import normalize

# Whisper's initial prompt is limited to ~224 tokens; keep the term list short.
MAX_PROMPT_CHARS = 400
# One-letter Hebrew prefixes that attach to the next word (the, and, in, to, from, that, as).
HEBREW_PREFIXES = set("הובלמשכ")


@dataclass
class Glossary:
    terms: list[str]
    variants: dict[str, str] = field(default_factory=dict)  # variant -> term

    @classmethod
    def from_csv(cls, path: str | Path) -> "Glossary":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Glossary file not found: {path}")
        terms: list[str] = []
        variants: dict[str, str] = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "term" not in reader.fieldnames:
                raise ValueError(f"{path}: CSV must have a 'term' column")
            for row in reader:
                term = (row.get("term") or "").strip()
                if not term:
                    continue
                terms.append(term)
                for v in (row.get("variants") or "").split("|"):
                    v = normalize(v)
                    if v:
                        variants[v] = term
        return cls(terms, variants)

    def prompt(self, max_chars: int = MAX_PROMPT_CHARS) -> str:
        """Context text for Whisper's initial_prompt: a Hebrew lead plus terms."""
        lead = "הרצאה במדעי המחשב. מונחים: "
        out = lead
        for t in self.terms:
            piece = t + ", "
            if len(out) + len(piece) > max_chars:
                break
            out += piece
        return out.rstrip(", ") + "."

    def correct(self, text: str, fuzzy_threshold: float = 0.85) -> str:
        """Replace known variants (exact, then fuzzy) with the canonical term.

        Works on normalized text, so punctuation is dropped from the output.
        Longer variants are matched first so "האש טייבל" wins over "האש".
        """
        words = normalize(text).split()
        if not words:
            return ""
        by_len: dict[int, dict[str, str]] = {}
        for v, term in self.variants.items():
            by_len.setdefault(len(v.split()), {})[v] = term

        out: list[str] = []
        i = 0
        while i < len(words):
            replaced = False
            for k in sorted(by_len, reverse=True):
                if i + k > len(words):
                    continue
                chunk = " ".join(words[i:i + k])
                prefix, term = self._match(chunk, by_len[k], fuzzy_threshold)
                if term:
                    if prefix:
                        out.append(prefix)
                    out.append(term)
                    i += k
                    replaced = True
                    break
            if not replaced:
                out.append(words[i])
                i += 1
        return " ".join(out)

    def _match(self, chunk: str, table: dict[str, str], threshold: float) -> tuple[str, str | None]:
        """Return (prefix, term). Order: exact, exact without a Hebrew prefix
        ("הסטאק" = "ה" + "סטאק"), fuzzy without prefix, fuzzy on the whole chunk.
        Exact matches win so a prefix is never swallowed by a fuzzy match."""
        has_prefix = len(chunk) > 1 and chunk[0] in HEBREW_PREFIXES
        rest = chunk[1:] if has_prefix else None
        if chunk in table:
            return "", table[chunk]
        if rest and rest in table:
            return chunk[0], table[rest]
        if rest:
            term = self._fuzzy(rest, table, threshold)
            if term:
                return chunk[0], term
        return "", self._fuzzy(chunk, table, threshold)

    @staticmethod
    def _fuzzy(chunk: str, table: dict[str, str], threshold: float) -> str | None:
        if len(chunk) < 4:  # short words give too many false matches
            return None
        best, best_score = None, threshold
        for v, term in table.items():
            score = SequenceMatcher(None, chunk, v).ratio()
            if score >= best_score:
                best, best_score = term, score
        return best
