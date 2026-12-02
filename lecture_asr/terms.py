"""Bilingual terminology: detect, classify, link and render CS/AI terms.

Every term mention in a transcript belongs to one class:
    EN    - the term was written in English ("confusion matrix")
    HE    - a Hebrew translation of the term ("מטריצת הבלבול")
    LOAN  - a Hebrew-script loanword ("מטריצה", "וקטור")
    O     - not a term (every other word)

Lexicon CSV columns (one row per sense):
    id         canonical id, e.g. confusion_matrix
    en         English form(s), "|"-separated
    he         Hebrew translation form(s), "|"-separated (may be empty)
    loan       Hebrew-script loanword form(s), "|"-separated (may be empty)
    homophone  1 if a loan form is also an ordinary Hebrew word ("טיל" = missile)
    cues       context words that point to this sense, "|"-separated

The same surface form may appear in several rows ("דיוק" -> accuracy, precision):
context cues pick the sense. A homophone with no supporting cue is left as an
ordinary word.
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import normalize, tokens

CLASSES = ("EN", "HE", "LOAN", "O")
HEBREW_PREFIXES = set("הובלמשכ")
CONTEXT_WINDOW = 15  # tokens on each side used for cue matching


@dataclass
class Sense:
    id: str
    en: str                      # display form
    homophone: bool = False
    cues: set[str] = field(default_factory=set)


@dataclass
class Mention:
    start: int                   # token index (inclusive)
    end: int                     # token index (exclusive)
    surface: str
    cls: str                     # EN | HE | LOAN
    sense: Sense
    prefix: str = ""             # Hebrew prefix letter split off the first token
    ambiguous: bool = False      # several senses scored equally


def _split(cell: str | None) -> list[str]:
    return [normalize(x) for x in (cell or "").split("|") if normalize(x)]


class Lexicon:
    def __init__(self):
        # normalized form -> list of (class, Sense)
        self.forms: dict[str, list[tuple[str, Sense]]] = {}
        self.senses: dict[str, Sense] = {}
        self.max_len = 1

    @classmethod
    def from_csv(cls, path: str | Path) -> "Lexicon":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Lexicon file not found: {path}")
        lex = cls()
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = {"id", "en"} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
            for row in reader:
                sid = (row.get("id") or "").strip()
                en_forms = _split(row.get("en"))
                if not sid or not en_forms:
                    continue
                sense = Sense(
                    id=sid,
                    en=(row.get("en") or "").split("|")[0].strip(),
                    homophone=(row.get("homophone") or "").strip() == "1",
                    cues=set(_split(row.get("cues"))),
                )
                lex.senses[sid] = sense
                for cls_name, forms in (("EN", en_forms),
                                        ("HE", _split(row.get("he"))),
                                        ("LOAN", _split(row.get("loan")))):
                    for form in forms:
                        lex.forms.setdefault(form, []).append((cls_name, sense))
                        lex.max_len = max(lex.max_len, len(form.split()))
        return lex

    # ---- detection -------------------------------------------------------

    def _lookup(self, words: list[str], i: int, k: int):
        """Return (prefix, entries) for words[i:i+k], trying a Hebrew prefix."""
        chunk = " ".join(words[i:i + k])
        if chunk in self.forms:
            return "", self.forms[chunk]
        if len(words[i]) > 1 and words[i][0] in HEBREW_PREFIXES:
            stripped = " ".join([words[i][1:]] + words[i + 1:i + k])
            if stripped in self.forms:
                return words[i][0], self.forms[stripped]
        return "", None

    def detect(self, text: str) -> tuple[list[str], list[Mention]]:
        words = tokens(text)
        mentions: list[Mention] = []
        i = 0
        while i < len(words):
            for k in range(min(self.max_len, len(words) - i), 0, -1):
                prefix, entries = self._lookup(words, i, k)
                if entries:
                    m = self._resolve(words, i, i + k, prefix, entries)
                    if m:
                        mentions.append(m)
                        i += k
                        break
            else:
                i += 1
        return words, mentions

    def _resolve(self, words, start, end, prefix, entries) -> Mention | None:
        """Pick a sense by context cues. Homophones need at least one cue."""
        lo, hi = max(0, start - CONTEXT_WINDOW), min(len(words), end + CONTEXT_WINDOW)
        ctx_words = words[lo:start] + words[end:hi]
        # Match cues with and without a Hebrew prefix ("ברשימה" contains "רשימה").
        stripped = [w[1:] if len(w) > 1 and w[0] in HEBREW_PREFIXES else w for w in ctx_words]
        contexts = (" " + " ".join(ctx_words) + " ", " " + " ".join(stripped) + " ")

        def score(sense: Sense) -> int:
            return sum(1 for c in sense.cues if any(f" {c} " in ctx for ctx in contexts))

        scored = sorted(((score(s), cls, s) for cls, s in entries),
                        key=lambda t: t[0], reverse=True)
        best_score, cls, sense = scored[0]
        if sense.homophone and best_score == 0:
            return None  # "טיל" with no CS context is just a word
        ambiguous = len(scored) > 1 and scored[1][0] == best_score
        surface = " ".join(words[start:end])
        return Mention(start, end, surface, cls, sense, prefix, ambiguous)

    # ---- output ----------------------------------------------------------

    def labels(self, text: str) -> tuple[list[str], list[str], list[str | None]]:
        """Per-token class labels and sense ids (None for O)."""
        words, mentions = self.detect(text)
        labels = ["O"] * len(words)
        ids: list[str | None] = [None] * len(words)
        for m in mentions:
            for j in range(m.start, m.end):
                labels[j], ids[j] = m.cls, m.sense.id
        return words, labels, ids

    def render(self, text: str) -> str:
        """Rendering policy for the study transcript:
        EN   -> English form as said
        HE   -> Hebrew as said + (English term)
        LOAN -> Hebrew as said + (English term); an acoustic language decision
                may later switch it to the English form
        """
        words, mentions = self.detect(text)
        out: list[str] = []
        i = 0
        for m in mentions:
            out.extend(words[i:m.start])
            if m.cls == "EN":
                out.append(" ".join(words[m.start:m.end]))
            else:
                out.append(f"{' '.join(words[m.start:m.end])} ({m.sense.en})")
            i = m.end
        out.extend(words[i:])
        return " ".join(out)


# ---- gold annotations ----------------------------------------------------

def parse_annotated(line: str) -> tuple[list[str], list[str], list[str | None]]:
    """Parse a gold line where terms are marked as [surface|CLASS|id].

    Example: "נחשב את [מטריצת הבלבול|HE|confusion_matrix] של המודל"
    Returns tokens, per-token labels and per-token ids, tokenized exactly as
    the system tokenizes plain text.
    """
    words: list[str] = []
    labels: list[str] = []
    ids: list[str | None] = []
    rest = line
    while rest:
        open_i = rest.find("[")
        if open_i == -1:
            plain, rest = rest, ""
        else:
            plain, rest = rest[:open_i], rest[open_i + 1:]
        for w in tokens(plain):
            words.append(w)
            labels.append("O")
            ids.append(None)
        if open_i == -1:
            break
        # "ה[דיוק|...]": a prefix glued to the mention is part of its first token,
        # exactly as the system sees "הדיוק".
        glued = plain and not plain[-1].isspace() and words and labels[-1] == "O"
        glue = words.pop() if glued else ""
        if glued:
            labels.pop()
            ids.pop()
        close_i = rest.find("]")
        if close_i == -1:
            raise ValueError(f"Unclosed '[' in annotated line: {line!r}")
        parts = rest[:close_i].split("|")
        rest = rest[close_i + 1:]
        if len(parts) != 3 or parts[1] not in CLASSES[:3]:
            raise ValueError(f"Bad mention {parts!r}; use [surface|EN/HE/LOAN|id]")
        for n, w in enumerate(tokens(parts[0])):
            words.append(glue + w if n == 0 else w)
            labels.append(parts[1])
            ids.append(parts[2].strip())
    return words, labels, ids
