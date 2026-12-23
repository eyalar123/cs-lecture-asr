# CS-Lecture ASR

**Terminology-aware transcription of Hebrew computer-science lectures.**

Final project, *Final Projects in Computer Science* (Dr. Yair Even-Zohar), 2026–2027 · Team: Eyal Kalmanovich, Iris Halman

> **Current stage: planning.** We are preparing the review and alternatives (class 4). Nothing has been run on real lectures yet.

## The problem

Hebrew CS lectures mix three kinds of terminology:

| Kind | Example |
|---|---|
| English term said in English | "hash table", "gradient descent" |
| Hebrew term | "מטריצת הבלבול" (confusion matrix), "דיוק" (accuracy or precision) |
| Loanword or homophone | "מטריצה", "וקטור"; "טיל" vs "tail" |

General speech-to-text tools garble the English terms and cannot link the Hebrew ones to the terminology students use in exams and papers. A student who missed a lecture is left with an unusable transcript.

## What we plan to do

1. Compare low-cost ways to recognize English terms inside Hebrew speech (prompting, light fine-tuning, correction), against Whisper and ivrit.ai as they are.
2. Build a bilingual lexicon for one ML course and detect and link every term mention, including ambiguous ones.
3. Test whether pronunciation can tell if a loanword or homophone was meant in Hebrew or in English.
4. Measure everything on a hand-transcribed, annotated test set of ML lectures.

## Milestones

| Class | Deliverable | Status |
|---|---|---|
| 2 | One-page proposal – [docs/01-proposal.md](docs/01-proposal.md) | Submitted; revised after the meeting on 2026-12-02 |
| 4 | Review and alternatives – [docs/02-review-and-alternatives.md](docs/02-review-and-alternatives.md) | **In progress** |
| 6 | Requirements – [docs/03-requirements.md](docs/03-requirements.md) | Early draft, not yet due |
| 8 | Detailed design – [docs/04-detailed-design.md](docs/04-detailed-design.md) | Early draft, not yet due |
| 10 | First runnable version | Not started |
| 11–13 | Presentation and demo | Not started |

**Next step:** a feasibility experiment – record 20 minutes of an ML lecture (with consent), transcribe and annotate it by hand, and run the baseline models on it.

## Repository layout

```
docs/          course submissions (the main content at this stage)
data/          sample term lists and toy examples; lecture recordings stay private
lecture_asr/   early exploratory code for the feasibility experiment (not the final system)
tests/         tests for the exploratory code
```

The exploratory code can be tried with Python 3.10+ (`python -m unittest discover -s tests -t .`); see [data/README.md](data/README.md) for the data and privacy rules.
