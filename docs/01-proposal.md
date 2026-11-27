# CS-Lecture ASR: Domain-Adapted Hebrew Transcription for Study

**One-page proposal (class 2)** · Team: [Student A], [Student B] · 2026-11-27

## 1. Problem and user

Our users are Israeli CS students who miss a lecture or need to review one before an exam. Lectures are in Hebrew but full of English terms ("recursion on the stack", "hash table", "thread"). General speech-to-text tools garble exactly these terms, so the transcripts are unusable for study. Today students rely on friends' notes or re-watch a 3-hour recording.

We will build and evaluate a domain-adapted Hebrew speech-recognition pipeline for CS lectures that transcribes English technical terms correctly, and deliver its output as a timestamped study transcript with a topic summary.

## 2. First version

One journey: upload a recorded lecture, get a study package back.

| Priority | Capability |
|---|---|
| Must | Upload an audio file (up to 90 minutes, Hebrew with English terms) |
| Must | Transcript with timestamps |
| Must | Glossary-based term biasing and correction |
| Must | Evaluation report (WER, term recall) against both baselines |
| Should | Summary organized by lecture topic |
| Should | 5 review questions linked to transcript timestamps |

**Excluded from the first version:** live (real-time) transcription, slides or video analysis, speaker identification, languages other than Hebrew, and a native mobile app.

### Technical contribution and baseline

Our contribution is domain adaptation of Hebrew speech recognition to CS lectures, plus an evaluation set that measures it. We will implement and compare three techniques:

1. Glossary prompt biasing: feeding course terms to Whisper as context.
2. Light fine-tuning (LoRA) on a few hours of transcribed CS lectures, on free Colab.
3. Post-correction that maps misrecognized terms back to the glossary.

**Baselines:** off-the-shelf Whisper large-v3 and the existing [ivrit.ai](https://huggingface.co/ivrit-ai) Hebrew models, with no changes. The summary step uses an LLM over the transcript; it is not our main contribution.

## 3. Success and feasibility

### Success check

Fixed test set: 3 hours from at least 3 lecturers and 2 courses, transcribed by hand, sharing no lecturer or lecture with the fine-tuning data. Initial targets, to be agreed with the lecturer:

| Measure | Target |
|---|---|
| Word error rate (WER) on the test set | 25% lower than the best baseline |
| Glossary term recall (terms transcribed correctly) | at least 85% |
| Processing time for a 90-minute lecture | under 15 minutes on free Colab |

We will also ask 5 students to rate summary coverage from 1 to 5 against a lecturer-provided topic list, and record their difficulties.

### Feasibility

The largest uncertainty is whether baseline models already handle real lectures well, leaving little to improve, or fail so badly that adaptation cannot fix them.

**One-week experiment:** record 20 minutes of a CS lecture (with the lecturer's permission), transcribe it by hand, and run both baselines. We will continue if baseline WER is between 15% and 50% and English terms account for a large share of the errors. Otherwise we will narrow the domain or change the contribution.

**Resources to confirm:** access to the gated ivrit.ai datasets and each model's license, permission to record 3+ hours of lectures, and enough free Colab GPU time for LoRA training.

**Fine-tuning data and privacy:** [N] hours of other CS lectures, transcribed by hand, from lecturers not in the test set, plus ivrit.ai data. Lecturers give written consent to recording, and recordings are not published.

## 4. Team and next action

| Member | Initial responsibility |
|---|---|
| [Student A] | Speech pipeline: baselines, biasing, fine-tuning, WER evaluation |
| [Student B] | Data and app: test-set recording and transcription, glossary, summary step, upload interface |

Each member works [X] hours per week; we meet every [day] and review each other's work. **Next action:** record and hand-transcribe the 20-minute lecture sample and run both baselines on it (owner: [Student A], due [date]).

**Open questions for the lecturer:** Is an external LLM API acceptable for the summary step? Should numerical targets be fixed now or in the requirements document?
