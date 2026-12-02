"""Command-line interface.

    python -m lecture_asr transcribe lecture.wav --mode prompt --glossary data/glossary/cs_terms.csv
    python -m lecture_asr evaluate ref.txt hyp.txt --glossary data/glossary/cs_terms.csv
    python -m lecture_asr correct hyp.txt --glossary data/glossary/cs_terms.csv
"""

import argparse
import json
import sys
from pathlib import Path

from .glossary import Glossary
from .metrics import term_recall, word_errors

EXIT_USER_ERROR = 2


def _read(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    return p.read_text(encoding="utf-8")


def cmd_transcribe(args) -> int:
    from .transcribe import plain_text, to_dicts, transcribe

    glossary = Glossary.from_csv(args.glossary) if args.glossary else None
    segments = transcribe(args.audio, args.model, args.mode, glossary, args.device)
    out = Path(args.out or Path(args.audio).with_suffix(""))
    out.with_suffix(".json").write_text(
        json.dumps({"model": args.model, "mode": args.mode, "segments": to_dicts(segments)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    out.with_suffix(".txt").write_text(plain_text(segments), encoding="utf-8")
    print(f"Wrote {out.with_suffix('.json')} and {out.with_suffix('.txt')} ({len(segments)} segments)")
    return 0


def cmd_evaluate(args) -> int:
    ref, hyp = _read(args.reference), _read(args.hypothesis)
    w = word_errors(ref, hyp)
    report = {
        "wer": round(w.wer, 4),
        "substitutions": w.substitutions,
        "deletions": w.deletions,
        "insertions": w.insertions,
        "reference_words": w.reference_words,
    }
    if args.glossary:
        tr = term_recall(ref, hyp, Glossary.from_csv(args.glossary).terms)
        report["term_recall"] = None if tr["recall"] is None else round(tr["recall"], 4)
        report["terms_found"] = f'{tr["found"]}/{tr["total"]}'
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_correct(args) -> int:
    glossary = Glossary.from_csv(args.glossary)
    print(glossary.correct(_read(args.text)))
    return 0


def cmd_terms(args) -> int:
    from .terms import Lexicon

    lex = Lexicon.from_csv(args.lexicon)
    for line in _read(args.text).splitlines():
        print(lex.render(line))
    return 0


def cmd_evaluate_terms(args) -> int:
    """Score term detection against gold lines annotated as [surface|CLASS|id]."""
    from .metrics import confusion_matrix, per_class_scores
    from .terms import CLASSES, Lexicon, parse_annotated

    lex = Lexicon.from_csv(args.lexicon)
    gold_labels, pred_labels = [], []
    linked = linked_ok = 0
    for n, line in enumerate(_read(args.annotated).splitlines(), 1):
        if not line.strip():
            continue
        gw, gl, gi = parse_annotated(line)
        pw, pl, pi = lex.labels(" ".join(gw))
        if gw != pw:
            raise ValueError(f"line {n}: tokenization mismatch between gold and system")
        gold_labels += gl
        pred_labels += pl
        for g_id, p_id in zip(gi, pi):
            if g_id is not None:
                linked += 1
                linked_ok += g_id == p_id
    matrix = confusion_matrix(gold_labels, pred_labels, CLASSES)
    scores = per_class_scores(matrix)
    report = {
        "confusion_matrix (rows=gold, cols=predicted)": matrix,
        "per_class": {c: {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}
                      for c, s in scores.items()},
        "linking_accuracy": round(linked_ok / linked, 4) if linked else None,
        "term_tokens": linked,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lecture_asr", description="Hebrew CS-lecture ASR tools")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="Transcribe an audio file")
    t.add_argument("audio")
    t.add_argument("--model", default="large-v3",
                   help="faster-whisper model name or path (e.g. large-v3, or an ivrit.ai CT2 model)")
    t.add_argument("--mode", default="baseline",
                   choices=["baseline", "prompt", "correct", "prompt+correct"])
    t.add_argument("--glossary")
    t.add_argument("--device", default="auto", help="auto | cpu | cuda")
    t.add_argument("--out", help="Output path without extension (default: next to the audio)")
    t.set_defaults(func=cmd_transcribe)

    e = sub.add_parser("evaluate", help="WER and term recall of a hypothesis vs a reference")
    e.add_argument("reference")
    e.add_argument("hypothesis")
    e.add_argument("--glossary")
    e.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("correct", help="Apply glossary post-correction to a transcript")
    c.add_argument("text")
    c.add_argument("--glossary", required=True)
    c.set_defaults(func=cmd_correct)

    tm = sub.add_parser("terms", help="Detect and gloss CS terms (EN / HE / LOAN) in a transcript")
    tm.add_argument("text")
    tm.add_argument("--lexicon", required=True)
    tm.set_defaults(func=cmd_terms)

    et = sub.add_parser("evaluate-terms",
                        help="Confusion matrix and linking accuracy vs gold [surface|CLASS|id] lines")
    et.add_argument("annotated")
    et.add_argument("--lexicon", required=True)
    et.set_defaults(func=cmd_evaluate_terms)
    return p


def main(argv=None) -> int:
    # Windows consoles default to a legacy code page; make Hebrew output work.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USER_ERROR
