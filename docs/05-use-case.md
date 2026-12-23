# Use Case: Get a Lecture Transcript with Explained Terms

**One feature end to end (lesson 05)** · Team: Eyal Kalmanovich, Iris Halman · Draft 2026-12-23

## 1. The feature

A student uploads a recorded lecture and gets a transcript. Next to each Hebrew CS term, the transcript shows the English term.

| Item | Detail |
|---|---|
| Actor | A CS student who missed a lecture or is reviewing before an exam |
| Goal | Read the lecture and know the English name of every term |
| Requirements covered | R1, R2, R6, R12, R13, R14, R16 ([requirements](03-requirements.md)) |
| Trigger | The student submits an audio file |
| Before we start | The lecturer agreed to the recording; the audio is WAV, MP3, M4A, FLAC or OGG; a term list exists for the course |
| Normal outcome | A transcript with timestamps, with terms explained |
| If it fails | A clear error message and no transcript file |

**What exists today.** The steps are built separately and are not connected yet.

| Part | State |
|---|---|
| Find terms in text, choose the meaning, add the English term | Works in the prototype, on typed sentences we wrote |
| Turn audio into text | Code written, never run on a real lecture |
| One command that does both | Planned |

## 2. Example

The lecturer says a sentence about a model with many false positives:

| Stage | Text |
|---|---|
| Speech recognized as | הדיוק נמוך כי יש הרבה חיובי שגוי |
| Student reads | הדיוק (precision) נמוך כי יש הרבה חיובי שגוי |

"דיוק" can mean *accuracy* or *precision*. The words "חיובי שגוי" (false positive) nearby point to *precision*.

## 3. Main flow

| Step | Interaction | Result |
|---|---|---|
| 1 | The student submits the audio file | The request holds the file and the course term list |
| 2 | The system checks the file and the term list | Continue, or explain the error |
| 3 | The speech model turns the audio into text | Text segments with start and end times |
| 4 | The system looks for terms in each segment | "הדיוק" is found: the prefix "ה" plus the term "דיוק" |
| 5 | The system compares the nearby words with the hint words of each meaning | *accuracy*: 0 hints; *precision*: 1 hint ("חיובי שגוי") |
| 6 | The system adds the English term in parentheses | "הדיוק (precision) ..." |
| 7 | The system saves the transcript | The student opens and reads it |

## 4. Other paths

| Case | Expected behavior | State |
|---|---|---|
| The term was said in English ("recall") | Leave it as it is | Works |
| A word that only sometimes is a term, with no hint nearby ("טיל" in a news sentence) | Leave it as an ordinary word | Works |
| Two meanings and no hint nearby ("הדיוק חשוב") | Show both: "הדיוק (accuracy / precision?)" | **To fix:** the prototype silently shows the first meaning, *accuracy* |
| Audio file missing or wrong format | Error message, no transcript file | Works; the wrong-format case was tried by hand and has no automated test yet |
| Term list missing | Error message, no transcript file | Works in the terms command |
| The speech model fails in the middle | Error message, no partial transcript | Planned |

The third row is the design correction we found by tracing this use case: a guess must not look like a certain answer.

## 5. Responsibilities

| Part | Responsibility | Boundary |
|---|---|---|
| Command line (`cli.py`) | Take the request, show the result or error | The only part the student touches |
| Transcription (`transcribe.py`) | Check the audio, produce text with times | Calls the external speech model |
| Terms (`terms.py`) | Find terms, choose the meaning, add the English term | Works on text only; knows nothing about audio |
| Term list (`ml_terms.csv`) | Hold the terms, their forms and hint words | Edited by the team, not by the student |
| Speech model (Whisper or ivrit.ai) | Recognize speech | External; not written by us |

## 6. Data and rules

| Data | Essential detail | Rule that must always hold |
|---|---|---|
| Segment | start, end, text | start is before end; segments are in time order |
| Term meaning | id, English name, Hebrew forms, hint words | Every meaning has an id and an English name |
| Term found in the text | position, class (English, Hebrew or loanword), meaning, "unsure" mark | Two found terms never overlap; the longest match wins |
| Transcript | model used, list of segments | The lecturer's words are never replaced, only added to |

## 7. Interface contract

| Item | Planned command |
|---|---|
| Operation | `python -m lecture_asr transcribe <audio> --lexicon <term list>` |
| Input | One audio file and one course term list (CSV) |
| Success | Exit code 0; a `.txt` file to read and a `.json` file with times and terms |
| Expected failures | Missing file, unsupported format, missing or invalid term list: message and exit code 2 |
| Unexpected failure | Stop with a diagnostic message; no transcript file |

Today `transcribe` has no `--lexicon` option. Term handling runs separately, on a text file:
`python -m lecture_asr terms <text> --lexicon <term list>`

## 8. Decision: how to choose between two meanings

- **Context:** the same Hebrew word can have two English meanings, and a wrong one misleads the student.
- **Options:** always take the first meaning; use hint words nearby; ask a language model.
- **Choice:** hint words. They are simple, free, and we can explain every decision. In our demo sentences they separate *accuracy* from *precision*; this is not evidence for real lectures.
- **Cost we accept:** someone must write hint words for every ambiguous term, and some sentences will have none.
- **When we would reconsider:** if the 20-minute experiment shows that many ambiguous terms have no hint nearby.

## 9. Acceptance tests

| # | Given | When | Then | State |
|---|---|---|---|---|
| T1 | "הדיוק נמוך כי יש הרבה חיובי שגוי" | Terms are processed | "דיוק" is explained as *precision* | Passes |
| T2 | "הדיוק על סט הבדיקה הוא תשעים אחוז" | Terms are processed | "דיוק" is explained as *accuracy* | Passes |
| T3 | "בחדשות דיברו על טיל שנורה הבוקר" | Terms are processed | The sentence is unchanged | Passes |
| T4 | "הדיוק חשוב" | Terms are processed | Both meanings are shown | Fails today |
| T5 | An audio path that does not exist | The student runs `transcribe` | Error, exit code 2, no transcript file | Passes |
| T6 | A 20-minute lecture recording | The student runs the full command | A transcript with times and explained terms | Not possible yet |

**Next coding task:** make T4 pass by showing both meanings when the system is unsure.
