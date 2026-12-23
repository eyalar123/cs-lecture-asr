# Detailed Design: CS-Lecture ASR

**Detailed design (class 8)** · Team: Eyal Kalmanovich, Iris Halman · Draft 2026-11-27

The core feature designed end to end is **R4 + R5: glossary-based correction of English terms, measured against a reference transcript.** It is where the project's contribution becomes executable and testable.

## 1. Architecture

One Python package with clear internal modules, run from a command line. No server in the first version: the course demo is "upload a file, get a transcript and an evaluation", which a CLI serves with the least integration work (see the decision record).

```
audio file ──► transcribe.py ──► segments (.json/.txt) ──► glossary.correct() ──► corrected transcript
                    ▲                                                                   │
           glossary.prompt()                                                            ▼
                    │                                         reference ──► metrics.py ──► WER / term recall report
              glossary.csv                                                 (normalize.py)
```

| Part | Responsibility | Boundary |
|---|---|---|
| `cli.py` | Parse commands, map errors to exit codes, write output files | Only module that touches the console |
| `transcribe.py` | Validate audio, run the ASR model, apply the chosen mode | Calls faster-whisper (external library) |
| `glossary.py` | Load the CSV, build the prompt, correct terms | Pure functions, no I/O except loading |
| `normalize.py` | Canonical text form for comparison | Pure functions |
| `metrics.py` | WER (S/D/I) and term recall | Pure functions |
| faster-whisper | Speech-to-text inference | External; model name pinned per run |
| LLM API (R7, Should) | Topic summary | External; isolated behind one function |

### Terminology layer (added after the meeting on 2026-12-02)

```
transcript ──► terms.detect() ──► mentions (EN / HE / LOAN + candidate senses)
                    ▲                     │
            ml_terms.csv lexicon          ▼
                               context cues pick the sense ──► [acoustic language decision, Should]
                                                                         │
                                                                         ▼
                                               render(): EN as said · HE/LOAN + (English term)
```

| Part | Responsibility |
|---|---|
| `terms.py` `Lexicon` | Load the lexicon; longest-match detection with Hebrew prefix handling |
| `terms.py` `_resolve` | Score each candidate sense by context cues within ±15 tokens; a homophone needs at least one cue |
| `terms.py` `render` | Apply the rendering policy |
| `terms.py` `parse_annotated` | Read gold `[surface|CLASS|id]` lines, tokenized exactly like the system |
| `metrics.py` | Confusion matrix and per-class precision, recall, F1 |

## 2. Data model and invariants

| Entity | Fields | Invariant |
|---|---|---|
| Segment | `start`, `end` (seconds), `text` | `0 ≤ start < end`; segments in time order |
| Transcript file | `model`, `mode`, `segments[]` | Records how it was produced, so every result is reproducible |
| Glossary entry | `term`, `variants` (`|`-separated) | `term` not empty; each variant maps to exactly one term |
| Reference transcript | plain text, UTF-8 | Never empty; never used for fine-tuning |
| Lexicon sense | `id`, `en`, `he` forms, `loan` forms, `homophone`, `cues` | One row per sense; a form may map to several senses ("דיוק") |
| Term mention | `start`, `end`, `surface`, `cls` (EN/HE/LOAN), `sense`, `prefix`, `ambiguous` | Mentions do not overlap; longest match wins |
| Evaluation report | `wer`, `substitutions`, `deletions`, `insertions`, `reference_words`, `term_recall`, `terms_found` | `wer = (S+D+I)/N`; `found ≤ total` |

**Normalization rule (applied to both sides before any metric):** NFC, remove niqqud, lowercase Latin, punctuation → space, split a Hebrew prefix glued to a Latin word ("הstack" → "ה stack"), collapse spaces.

## 3. Core interaction and failure path

| Step | Interaction | Result |
|---|---|---|
| 1 | User runs `transcribe lecture.wav --mode prompt+correct --glossary cs_terms.csv` | CLI parses arguments |
| 2 | `transcribe` checks the file exists and the format is supported | Continue, or controlled error (exit 2) |
| 3 | Glossary loads; prompt is built and truncated to the limit | Continue, or "CSV must have a 'term' column" |
| 4 | faster-whisper decodes with `language="he"` (forced; detection is unreliable for ivrit.ai models), `temperature=0`, VAD on, glossary as `initial_prompt` (first window) and `hotwords` (every window) | Segments, or "faster-whisper is not installed" |
| 5 | Each segment passes through `glossary.correct()` | Corrected segments |
| 6 | CLI writes `.json` and `.txt` | Success message with segment count |
| 7 | User runs `evaluate ref.txt lecture.txt --glossary cs_terms.csv` | JSON report: WER and term recall |

**Failure path:** any controlled error is raised before output files are written, so a failed run never leaves a partial transcript that looks like a result (R6).

**Correction algorithm (R4):** for each position, try glossary variants from longest to shortest. For each chunk: exact match → exact match without a one-letter Hebrew prefix (ה, ו, ב, ל, מ, ש, כ) → fuzzy match without the prefix → fuzzy match on the whole chunk (`difflib` ratio ≥ 0.85, chunks of 4+ characters only). Exact matches come first so a fuzzy match never swallows a prefix.

## 4. Interface contract

| Item | `evaluate` |
|---|---|
| Operation | `python -m lecture_asr evaluate <reference> <hypothesis> [--glossary <csv>]` |
| Input | Two UTF-8 text files; optional glossary CSV |
| Success | Exit 0; JSON on stdout with the report fields above |
| Expected failures | Missing file, empty reference, invalid glossary → `error: <message>` on stderr, exit 2 |
| Unexpected failure | Python traceback (a bug to fix, not a user error) |

| Item | `transcribe` |
|---|---|
| Operation | `python -m lecture_asr transcribe <audio> [--model M] [--mode baseline\|prompt\|correct\|prompt+correct] [--glossary csv] [--device auto\|cpu\|cuda] [--out path]` |
| Success | Exit 0; `<out>.json` and `<out>.txt` written |
| Expected failures | Missing audio, unsupported format, mode needs glossary, library missing → exit 2 |

## 5. Experiment design (how the design supports evaluation)

| Condition | Model | Prompt | Correction |
|---|---|---|---|
| B1 baseline | Whisper large-v3 | – | – |
| B2 baseline | ivrit.ai Whisper (CT2 version) | – | – |
| A1 | best of B1/B2 | glossary | – |
| A2 | best of B1/B2 | – | glossary |
| A3 | best of B1/B2 | glossary | glossary |
| A4 | LoRA fine-tuned on training lectures | glossary | glossary |

Each condition runs on the same test set with the same normalization. We report WER and term recall per lecturer, so one easy lecturer cannot hide a failure.

**Evaluation protocol**

| Step | Rule | Why |
|---|---|---|
| 1. Transcription guideline | Written before transcribing: term spelling (Latin), numbers, hesitations, cut student questions | References must be consistent and must not be copied from any system's output |
| 2. Inter-annotator agreement | Both team members transcribe the same 10 minutes; report WER between them | Shows how much error the reference itself contains |
| 3. Data split | Train / dev / test by lecture, and a held-out lecturer for the test | LoRA must generalize, not memorize one voice |
| 4. Glossary freeze | Terms from syllabus and slides; variants from train/dev baseline output only; frozen before the test run | Prevents leakage from the test set |
| 5. Scoring | WER plus term recall in two forms: strict (Latin only) and lenient (agreed Hebrew transliteration also counts) | Correction cannot win just by writing the format the metric expects |
| 6. Significance | Paired bootstrap over ~1-minute segments, 1,000 resamples, 95% intervals | With 3 lecturers, lecture-level resampling has too few units |
| 7. Seen vs unseen terms | Recall reported separately for terms that appear in LoRA training data and terms that do not | Separates generalization from memorization | **Hypothesis that could be refuted:** A3 lowers term errors but not overall WER, because terms are a small share of all words.

**Terminology experiments**

| Question | System | Baseline | Measure |
|---|---|---|---|
| Detect and classify mentions | Lexicon + prefix handling | Exact lookup, no prefix handling | Confusion matrix, macro F1 |
| Link ambiguous forms | Context cues, then an embedding or LLM classifier (Should) | First sense in the lexicon | Linking accuracy on ambiguous mentions |
| Spoken language of loanwords and homophones | Acoustic method on the word's audio span (Should) | Text-only rule (always Hebrew) | Accuracy on annotated loanwords |

## 6. Decision records

**DR1 – faster-whisper rather than Hugging Face `transformers` for inference**
- *Context:* Q3 requires a 90-minute lecture in under 15 minutes on a free GPU; the demo must also run on a laptop CPU.
- *Options:* `transformers` pipeline; faster-whisper (CTranslate2); OpenAI Whisper API.
- *Choice:* faster-whisper. It runs Whisper models with lower memory use and supports `initial_prompt` and VAD. ivrit.ai publishes CT2 versions of its models [to verify per model].
- *Consequences:* LoRA training (A4) uses `transformers` + PEFT, and the trained model must be converted to CT2 before evaluation. Reconsider if the conversion fails or loses accuracy.

**DR2 – CLI first, no web server**
- *Context:* the first complete journey must run by class 10; the team has 2 people.
- *Options:* CLI; FastAPI + web page; Android app (team has Kotlin experience).
- *Choice:* CLI now; a thin upload page later if time allows (R1 does not require one).
- *Consequences:* less polished demo. Reconsider if the lecturer requires a graphical interface.

**DR3 – Standard-library metrics instead of `jiwer`**
- *Context:* WER must be exactly reproducible and explainable in the oral exam.
- *Choice:* our own word-level Levenshtein with S/D/I counts, cross-checked against `jiwer` on sample files before the final report.
- *Consequences:* we own the correctness; unit tests cover the edge cases.

**DR4 – Rendering policy for terms (decided after the meeting on 2026-12-02)**
- *Context:* the lecturer asked for a transcript in which a reader sees no terminology errors, and asked us to decide how to treat Hebrew terms and loanwords.
- *Options:* replace Hebrew terms with English; keep Hebrew only; keep Hebrew and add the English term in parentheses.
- *Choice:* keep what was said and add the English term in parentheses. A loanword is written in the language it was pronounced in, once the acoustic decision exists; until then it gets a gloss.
- *Consequences:* the transcript stays faithful to the audio and searchable in both languages; it is longer. Reconsider if students in the evaluation find the glosses distracting.

## 7. Next implementation tasks

- [ ] Record and hand-transcribe the 20-minute feasibility sample (owner: to be decided).
- [ ] Run B1 and B2 on it and fill in the first results row (owner: to be decided).
- [ ] Add an experiment runner that runs every condition and writes one results table.
- [ ] Cross-check `metrics.word_errors` against `jiwer` on the sample.
- [ ] Gate post-correction by word confidence, so it changes only low-confidence or near-match spans (review, sources [13], [14]).
- [ ] Measure whether baselines write English terms in Hebrew or Latin script, and fix the normalization rule for it.
- [ ] Write the transcription guideline and measure inter-annotator agreement on 10 minutes.
- [ ] Add lenient term recall (transliteration map) and paired bootstrap intervals to `metrics.py`.
- [ ] Build the full ML lexicon (~200 terms) from the course syllabus and slides, with a Hebrew terminology source.
- [ ] Write the term annotation guideline and annotate the 20-minute sample.
- [ ] Acoustic language decision spike on loanwords (word audio span from ASR word timestamps).
- [ ] LoRA memory spike on Colab; fallback model if large-v3 does not fit: Whisper small or medium (the ivrit.ai turbo model is still ~0.8B parameters).
- [ ] LoRA fine-tuning notebook for Colab (A4).
