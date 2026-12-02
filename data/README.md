# Data

| Folder | Content | In git? |
|---|---|---|
| `glossary/` | Course term lists (`term,variants` CSV) | Yes |
| `samples/` | Tiny synthetic text examples for the README and tests | Yes |
| `recordings/` | Lecture audio | **No** - private |
| `transcripts/` | Hand-made reference transcripts | **No** - private |

**Note:** the variants in `glossary/cs_terms.csv` are illustrative examples for the tests. The real variant list is built only from baseline output on training/dev audio and frozen before the test run (no test-set leakage).

## Consent and privacy
- Record a lecture only with the lecturer's written consent.
- Recordings and transcripts stay out of the repository (`.gitignore`).
- Student voices (audience questions) are cut from the audio before it enters the dataset.
- Test set: at least 3 lecturers and 2 courses, with no lecturer or lecture shared with the fine-tuning data.
