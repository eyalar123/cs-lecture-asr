# CS-Lecture ASR

Terminology-aware transcription of Hebrew computer-science lectures. Hebrew lectures mix English terms ("hash table"), Hebrew terms ("מטריצת הבלבול" = confusion matrix) and loanwords ("מטריצה", "וקטור"). General speech-to-text tools garble the English terms and cannot link the Hebrew ones to the terminology students need. This project adapts Whisper-based models, detects and links terms in both languages, and measures every step against baselines.

Final project, *Final Projects in Computer Science* (Dr. Yair Even-Zohar), 2026–2027. Team: [Student A], [Student B].

## What it does now

| Command | What it does | Needs |
|---|---|---|
| `transcribe` | Audio → timestamped transcript, with optional glossary prompt and correction | `faster-whisper` |
| `correct` | Fixes known misrecognitions of English terms using a glossary | Python only |
| `evaluate` | WER (with S/D/I counts) and glossary term recall vs a reference | Python only |
| `terms` | Detects CS/AI terms (English, Hebrew, loanword), links them and adds the English term in parentheses | Python only |
| `evaluate-terms` | Confusion matrix (EN / HE / LOAN / O), per-class F1 and linking accuracy vs annotated text | Python only |

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/eyalar123/cs-lecture-asr.git
cd cs-lecture-asr
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-asr.txt   # only needed for `transcribe`
```

## Execution examples

Evaluate the bundled sample (no model needed):

```bash
python -m lecture_asr evaluate data/samples/ref_sample.txt data/samples/hyp_sample.txt --glossary data/glossary/cs_terms.csv
# wer: 0.5, term_recall: 0.0 (0/3)
```

Correct it with the glossary, then evaluate again:

```bash
python -m lecture_asr correct data/samples/hyp_sample.txt --glossary data/glossary/cs_terms.csv > corrected.txt
python -m lecture_asr evaluate data/samples/ref_sample.txt corrected.txt --glossary data/glossary/cs_terms.csv
# wer: 0.0, term_recall: 1.0 (3/3)
```

Detect and link terms in both languages:

```bash
python -m lecture_asr terms data/samples/terms_plain.txt --lexicon data/lexicon/ml_terms.csv
# הדיוק (accuracy) על סט הבדיקה ...   /   כאן הדיוק (precision) נמוך כי יש הרבה חיובי שגוי ...
python -m lecture_asr evaluate-terms data/samples/terms_annotated.txt --lexicon data/lexicon/ml_terms.csv
# confusion matrix, per-class F1, linking_accuracy
```

Transcribe a lecture (GPU recommended; on CPU use a short clip):

```bash
python -m lecture_asr transcribe lecture.wav --mode prompt+correct --glossary data/glossary/cs_terms.csv
```

The sample is a toy example that shows the pipeline works. Real results come from the private test set (see [data/README.md](data/README.md)).

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Project documents

| Milestone | Document |
|---|---|
| Class 2 – one-page proposal | [docs/01-proposal.md](docs/01-proposal.md) |
| Class 4 – review and alternatives | [docs/02-review-and-alternatives.md](docs/02-review-and-alternatives.md) |
| Class 6 – requirements | [docs/03-requirements.md](docs/03-requirements.md) |
| Class 8 – detailed design | [docs/04-detailed-design.md](docs/04-detailed-design.md) |
| Class 10 – runnable version | this repository |

## Repository layout

```
lecture_asr/   package: cli, transcribe, glossary, metrics, normalize
tests/         unit tests (standard library unittest)
data/          glossary and toy samples; recordings stay private
docs/          course submissions
```

## Limitations

- No results on real lectures yet: the 20-minute feasibility sample is the next task.
- LoRA fine-tuning (condition A4) and the topic summary (R7) are not implemented yet.
- Post-correction only fixes variants listed in the glossary, or ones close to them.
- The ML lexicon has 13 sample terms; the full course lexicon (~200 terms) and the acoustic language decision are next.
- Sense disambiguation uses keyword cues only; an embedding or LLM classifier is planned.
