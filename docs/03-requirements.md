# Requirements: CS-Lecture ASR

**Requirements document (class 6)** · Team: Eyal Kalmanovich, Iris Halman · Draft 2026-11-27

## 1. Scope and stakeholders

**Core journey:** a student uploads a recorded Hebrew ML lecture and receives a timestamped transcript in which every CS/AI term is correct: English terms as said, Hebrew terms with the English term in parentheses, and loanwords written in the language they were spoken in. The team measures every adaptation technique against the baselines on a fixed test set.

| Stakeholder | Question we ask them | What we need to learn |
|---|---|---|
| Student | How do you review a lecture you missed today? Which terms break transcripts? | Typical lecture length, terms, what a useful summary contains |
| Lecturer | May we record? Which terms are central to your course? | Consent, glossary content, topic list for summary evaluation |
| Course team | Where will the demo run? Is an external LLM API acceptable? | Deployment and resource constraints |

**Exclusions:** live transcription, slides or video, speaker identification, non-Hebrew lectures, native mobile app, user accounts.

## 2. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| R1 | The user uploads an audio file and receives a transcript | Must |
| R2 | Every transcript segment has start and end timestamps | Must |
| R3 | The user can supply a course glossary that biases recognition (prompt) | Must |
| R4 | The system post-corrects known misrecognitions to glossary terms | Must |
| R5 | The team can evaluate any transcript against a reference (WER, term recall) | Must |
| R6 | The system reports invalid input with a clear error and no partial output | Must |
| R7 | The system produces a summary organized by lecture topic | Should |
| R8 | The system generates 5 review questions linked to timestamps | Should |
| R9 | The user can choose the model and adaptation mode | Could |
| R10 | Real-time transcription during the lecture | Later |
| R11 | The team maintains a bilingual term lexicon (English, Hebrew, loanword forms, context cues) | Must |
| R12 | The system detects each term mention and classifies it as EN, HE or LOAN | Must |
| R13 | The system links each mention to its canonical term, using context for ambiguous forms ("דיוק") | Must |
| R14 | The transcript renders terms by policy: EN as said; HE and LOAN + English term in parentheses | Must |
| R15 | The team can score term detection against annotated text (confusion matrix, per-class F1, linking accuracy) | Must |
| R16 | A homophone ("טיל") is treated as a term only when the context supports it | Must |
| R17 | Acoustic decision whether a loanword or homophone was spoken in English or Hebrew | Should |

## 3. Acceptance criteria

**R1 – Transcribe an upload**
- *Given* a 90-minute Hebrew lecture in WAV, MP3, M4A, FLAC or OGG,
- *When* the user runs `transcribe` on it,
- *Then* the system writes a `.txt` and a `.json` transcript next to the file and reports the segment count.

**R2 – Timestamps**
- *Given* a completed transcript, *then* every JSON segment has `start < end`, both within the audio length, and segments are in time order.

**R3 – Glossary biasing**
- *Given* a glossary CSV with a `term` column, *when* the mode is `prompt`, *then* the terms are passed as Whisper's initial prompt, truncated to the prompt limit, and the run is recorded with its mode.
- *Also check:* mode `prompt` without a glossary fails with "needs --glossary" (R6).

**R4 – Post-correction**
- *Given* a transcript containing a listed variant (e.g. "האש טייבל"), *when* correction runs, *then* it becomes the term ("hash table"), a Hebrew prefix is kept ("הסטאק" → "ה stack"), and words not in the glossary are unchanged.

**R5 – Evaluation**
- *Given* a reference and a hypothesis, *when* the user runs `evaluate`, *then* the system prints WER with substitution, deletion and insertion counts, and term recall when a glossary is given.
- *Also check:* formatting differences (punctuation, case, niqqud) do not count as errors; an empty reference fails with a clear message.

**R6 – Failure cases**

| Case | Expected behavior | Evidence |
|---|---|---|
| Audio file missing | Error "Audio file not found", exit code 2 | No output files created |
| Unsupported format (e.g. `.mp4`) | Error listing supported formats | No output files created |
| Glossary without a `term` column | Error naming the file | No output files created |
| ASR library not installed | Error with the install command | No false success message |

**R7 – Topic summary** (Should)
- *Given* a transcript, *then* the summary lists topics in lecture order with a timestamp each. *Evaluation:* 5 students rate coverage 1–5 against the lecturer's topic list.

**R12–R16 – Terminology** (Must)
- *Given* the ML lexicon and the sentence "נחשב את מטריצת הבלבול", *when* `terms` runs, *then* the output is "נחשב את מטריצת הבלבול (confusion matrix)".
- *Given* "הדיוק על סט הבדיקה", *then* "דיוק" links to accuracy; *given* "הדיוק נמוך כי יש חיובי שגוי", *then* it links to precision.
- *Given* "דיברו על טיל שנורה", *then* "טיל" stays an ordinary word; *given* "ברשימה מקושרת נוסיף לטיל", *then* it links to tail.
- *Given* gold lines annotated as `[surface|CLASS|id]`, *when* `evaluate-terms` runs, *then* it prints the 4×4 confusion matrix (EN, HE, LOAN, O), per-class precision, recall and F1, and linking accuracy.
- *Also check:* a prefix glued to a term ("בוקטור") is still detected; an annotation with an unknown class is rejected.

## 4. Quality requirements

| ID | Requirement | Measurement |
|---|---|---|
| Q1 | Best adapted mode lowers WER by at least 25% relative to the best baseline | 3-hour test set, 3+ lecturers, 2+ courses, no overlap with training data |
| Q2 | Glossary term recall at least 85% | Same test set, glossary fixed before evaluation |
| Q3 | A 90-minute lecture is processed in under 15 minutes | Free Colab T4 GPU; record the GPU type and the time per run |
| Q4 | Results are repeatable | Fixed model version, `temperature=0`; two runs give the same WER |
| Q5 | Term recall is reported in two forms | **Strict:** only the Latin spelling counts ("stack"). **Lenient:** an agreed Hebrew transliteration also counts ("סטאק"). The lenient mapping is fixed before evaluation, kept separate from the correction glossary, and applied identically to every system |
| Q6 | Reference transcripts are consistent | Both team members transcribe the same 10-minute segment independently; WER between the two transcripts is reported as inter-annotator agreement |
| Q8 | Term class detection macro F1 at least 0.85 | Annotated 3-hour test set; confusion matrix over EN, HE, LOAN, O |
| Q9 | Linking accuracy on ambiguous forms at least 15 points above exact lookup without context | Ambiguous mentions in the test set, reported separately |
| Q10 | At least 90% of sentences judged free of terminology errors | 2 independent raters on 200 random sentences; agreement reported |
| Q7 | Differences between methods are not due to chance | Paired bootstrap confidence intervals over ~1-minute segments (same audio for every method); an interval that includes zero is reported as "no significant difference" |

Targets are initial values to agree with the lecturer.

## 5. Constraints

- **C1:** Training and evaluation run on free Colab; the demo runs on a laptop (CPU) with a short clip.
- **C2:** Lecture audio and reference transcripts stay private (lecturer consent); they are never committed to the repository.
- **C3:** Only models and datasets whose licenses allow academic use (to confirm for each ivrit.ai model).
- **C4:** Student voices (questions from the audience) are cut from the audio before it enters the dataset.
- **C5:** No test-set leakage. The glossary terms come from the syllabus and slides before anyone reads test transcripts; the list of misrecognition variants is built only from baseline output on training/dev audio and frozen before the test run.

## 6. Traceability

| ID | Component (design) | Test |
|---|---|---|
| R1, R2, R6 | `lecture_asr/transcribe.py`, `cli.py` | `tests/test_cli.py`; manual run on a 20-minute clip |
| R3, R4 | `lecture_asr/glossary.py` | `tests/test_glossary.py` |
| R5 | `lecture_asr/metrics.py`, `normalize.py` | `tests/test_metrics.py`, `tests/test_normalize.py` |
| R11–R16 | `lecture_asr/terms.py`, `data/lexicon/ml_terms.csv` | `tests/test_terms.py` |
| R15, Q8, Q9 | `metrics.confusion_matrix`, `cli.py evaluate-terms` | `tests/test_terms.py`; annotated test set |
| Q1, Q2 | Experiment runner (planned) | Results table in the final report |

**Largest missing detail:** the real test-set recordings; Q1–Q3 cannot be measured until the 20-minute feasibility sample exists.
