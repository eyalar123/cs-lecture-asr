# CS-Lecture ASR

Domain-adapted Hebrew speech recognition for computer-science lectures. Hebrew lectures are full of English technical terms ("hash table", "recursion", "thread") that general speech-to-text tools garble. This project adapts Whisper-based models to CS lectures and measures the improvement against off-the-shelf baselines.

Final project, *Final Projects in Computer Science* (Dr. Yair Even-Zohar), 2026–2027. Team: [Student A], [Student B].

## What it does now

| Command | What it does | Needs |
|---|---|---|
| `transcribe` | Audio → timestamped transcript, with optional glossary prompt and correction | `faster-whisper` |
| `correct` | Fixes known misrecognitions of English terms using a glossary | Python only |
| `evaluate` | WER (with S/D/I counts) and glossary term recall vs a reference | Python only |

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/<your-user>/cs-lecture-asr.git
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
