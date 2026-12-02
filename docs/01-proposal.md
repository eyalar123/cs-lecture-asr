# CS-Lecture ASR: Terminology-Aware Transcription of Hebrew CS Lectures

**One-page proposal (class 2), revised after the meeting on 2026-12-02** · Team: [Student A], [Student B]

## 1. Problem and user

Our users are Israeli CS students who miss a lecture or review one before an exam. A Hebrew CS lecture mixes three kinds of terminology:

| Kind | Example | What goes wrong today |
|---|---|---|
| English term said in English | "hash table", "gradient descent" | ASR writes "האש טייבל" or nonsense |
| Hebrew term | "מטריצת הבלבול", "דיוק" | Correct Hebrew, but the student cannot link it to the English term used in papers and exams; "דיוק" can mean accuracy or precision |
| Loanword or homophone | "מטריצה", "וקטור"; "טיל" vs "tail" | Unclear whether it was meant in English or Hebrew; a homophone can be a different word altogether |

We will build and evaluate a transcription pipeline that recognizes CS/AI terminology in both languages and renders it so that a reader sees no terminology errors.

## 2. First version

Domain for the first version: one course, Introduction to Machine Learning, with a lexicon of about 200 terms.

| Priority | Capability |
|---|---|
| Must | Timestamped transcript of an uploaded lecture (up to 90 minutes) |
| Must | ASR adaptation for English terms: glossary prompt and post-correction |
| Must | Bilingual term lexicon (Hebrew, English, loanword forms) for the course |
| Must | Term detection and linking: every mention classified as English, Hebrew term or loanword, and linked to its canonical term |
| Must | Rendering policy: English as said; Hebrew term + English term in parentheses |
| Must | Evaluation report: WER, term recall, confusion matrix of term classes, linking accuracy |
| Should | Context disambiguation of ambiguous terms ("דיוק" → accuracy or precision) beyond keyword cues |
| Should | Acoustic decision whether a loanword or homophone was spoken in English or Hebrew |
| Should | LoRA fine-tuning; topic summary |

**Excluded:** live transcription, slides or video, speaker identification, courses other than the chosen one, mobile app.

### Technical contribution and baseline

Three research questions, each with its own baseline:

1. **English terms:** which adaptation (glossary prompt, LoRA, post-correction) best transcribes English terms? Baseline: Whisper large-v3 and ivrit.ai, unchanged.
2. **Hebrew terms:** how accurately can we detect Hebrew-language terms and link them, including ambiguous ones, to the canonical term? Baseline: exact dictionary lookup without context.
3. **Spoken language:** does pronunciation (word-level acoustic language identification) decide better than text context whether a loanword or homophone was meant in English? Baseline: a text-only rule.

## 3. Success and feasibility

### Success check

Test set: 3 hours of ML lectures from 3+ lecturers, transcribed by hand, with every term mention annotated by class and canonical term. Initial targets, to agree with the lecturer:

| Measure | Target |
|---|---|
| WER on the test set | 25% lower than the best baseline |
| English term recall | at least 85% |
| Term class detection (confusion matrix), macro F1 | at least 0.85 |
| Linking accuracy on ambiguous terms | 15 points above the no-context baseline |
| Sentences a reader judges free of terminology errors | at least 90% (2 independent raters) |

### Feasibility

**Largest uncertainty:** whether word-level acoustic language identification works on short Hebrew/English loanwords. **One-week experiment:** record 20 minutes, annotate all term mentions, run both ASR baselines, and test one acoustic method on the loanwords. Continue with research question 3 if it beats the text-only rule on the sample; otherwise keep it as a reported negative result and focus on questions 1 and 2.

**Resources to confirm:** the Academy of the Hebrew Language terminology database (ML 2004, neural networks 2011: small and dated, so lecturers' own variants are collected too), ivrit.ai model licenses, lecturers' consent to record, free Colab GPU time.

## 4. Team and next action

| Member | Initial responsibility |
|---|---|
| [Student A] | Speech: ASR baselines, adaptation, acoustic language decision, WER |
| [Student B] | Language: lexicon, term detection and linking, disambiguation, annotation guideline, term metrics |

Each member works [X] hours per week; we meet every [day]. **Next action:** decide the rendering policy for loanwords and record the 20-minute sample (owner: [Student A], due [date]).

**Decisions taken after the meeting:** Hebrew terms stay in Hebrew with the English term in parentheses; a loanword is written by the language in which it was pronounced; the first version covers one ML course.
