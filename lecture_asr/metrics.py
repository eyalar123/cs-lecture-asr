"""Evaluation metrics: word error rate (WER) and glossary term recall."""

from dataclasses import dataclass

from .normalize import tokens


@dataclass
class WerResult:
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        if self.reference_words == 0:
            raise ValueError("Reference transcript is empty; WER is undefined.")
        return self.errors / self.reference_words


def word_errors(reference: str, hypothesis: str) -> WerResult:
    """Word-level Levenshtein alignment, returning S/D/I counts.

    WER = (S + D + I) / N, where N is the number of reference words.
    """
    ref = tokens(reference)
    hyp = tokens(hypothesis)
    n, m = len(ref), len(hyp)

    # dp[i][j] = (cost, S, D, I) for ref[:i] vs hyp[:j]
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            c, s, d, ins = dp[i - 1][j - 1]
            sub = (c + 1, s + 1, d, ins)
            c, s, d, ins = dp[i - 1][j]
            dele = (c + 1, s, d + 1, ins)
            c, s, d, ins = dp[i][j - 1]
            inse = (c + 1, s, d, ins + 1)
            dp[i][j] = min(sub, dele, inse, key=lambda t: t[0])

    _, s, d, ins = dp[n][m]
    return WerResult(s, d, ins, n)


def confusion_matrix(gold: list[str], pred: list[str], labels: tuple[str, ...]) -> dict:
    """matrix[g][p] = number of tokens with gold class g predicted as p."""
    if len(gold) != len(pred):
        raise ValueError(f"Gold and predicted lengths differ ({len(gold)} vs {len(pred)})")
    matrix = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, pred):
        matrix[g][p] += 1
    return matrix


def per_class_scores(matrix: dict) -> dict:
    """Precision, recall and F1 per class from a confusion matrix."""
    scores = {}
    for c in matrix:
        tp = matrix[c][c]
        predicted = sum(matrix[g][c] for g in matrix)
        actual = sum(matrix[c].values())
        p = tp / predicted if predicted else 0.0
        r = tp / actual if actual else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        scores[c] = {"precision": p, "recall": r, "f1": f1, "support": actual}
    return scores


def _count_phrase(words: list[str], phrase: list[str]) -> int:
    k = len(phrase)
    return sum(1 for i in range(len(words) - k + 1) if words[i:i + k] == phrase)


def term_recall(reference: str, hypothesis: str, terms: list[str]) -> dict:
    """Share of glossary-term occurrences in the reference that the hypothesis
    also contains (counted per term, capped at the reference count).

    Returns {"recall": float | None, "found": int, "total": int, "per_term": {...}}.
    recall is None when no glossary term occurs in the reference.
    """
    ref = tokens(reference)
    hyp = tokens(hypothesis)
    found = total = 0
    per_term = {}
    for term in terms:
        phrase = tokens(term)
        if not phrase:
            continue
        in_ref = _count_phrase(ref, phrase)
        if in_ref == 0:
            continue
        in_hyp = min(_count_phrase(hyp, phrase), in_ref)
        per_term[term] = (in_hyp, in_ref)
        found += in_hyp
        total += in_ref
    return {
        "recall": found / total if total else None,
        "found": found,
        "total": total,
        "per_term": per_term,
    }
