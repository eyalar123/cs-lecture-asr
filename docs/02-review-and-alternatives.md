# Review and Alternatives

**Project:** CS-Lecture ASR – Terminology-Aware Transcription of Hebrew CS Lectures
**Team:** Eyal Kalmanovich, Iris Halman
**Course:** Final Projects in Computer Science, Dr. Yair Even-Zohar – class 4 submission
**Date:** 2026-12-02

---

## 1. Scope and search approach

**Problem in one sentence.** Hebrew CS lectures mix English terms ("hash table"), Hebrew terms ("מטריצת הבלבול" – confusion matrix) and loanwords ("מטריצה", "וקטור"); students need a transcript in which all of them are correct and linked to the terminology they use in exams and papers.

**Decision questions.** The review supports four planning decisions:

1. **Gap:** Do existing Hebrew speech-recognition models or products already transcribe CS terminology well enough?
2. **English terms:** Which low-cost approach is most promising for English terms spoken inside Hebrew speech: prompting, light fine-tuning, or correction after recognition?
3. **Hebrew terms:** Which resources and methods can link a term spoken in Hebrew to its English concept, including ambiguous terms ("דיוק" = accuracy or precision)?
4. **Spoken language:** Can pronunciation tell whether a loanword or a cross-language homophone ("טיל" vs "tail") was meant in Hebrew or in English?

**Source selection.** Peer-reviewed papers and arXiv preprints from known groups for methods; official documentation and model cards for tools and licences; vendor pages only to answer "is Hebrew supported?". Community sources are marked as weak evidence. Every source was opened, and its title, authors, year and link were checked.

**Boundaries.** Whisper-family models, because the strongest Hebrew models are built on Whisper. Out of scope: training a recognizer from scratch, streaming recognition, speaker identification and summarization.

**Search log**

| # | Query or location | Date |
|---|---|---|
| S1 | arXiv 2212.04356, 2307.08720; huggingface.co/ivrit-ai; "Hebrew English code-switching speech recognition" | 2026-11-27 |
| S2 | "Whisper prompt contextual biasing rare words"; "post-ASR error correction LLM" | 2026-11-27 |
| S3 | "LoRA Whisper parameter-efficient"; Hugging Face PEFT speech-recognition guide | 2026-11-27 |
| S4 | Google Cloud and Azure speech language-support pages; "Otter.ai Hebrew" | 2026-11-27 |
| S5 | terms.hebrew-academy.org.il (machine learning and neural network dictionaries) | 2026-12-02 |
| S6 | "word-level language identification code-switched speech"; "LinCE benchmark"; "multilingual entity linking" | 2026-12-02 |
| S7 | "universal phone recognizer Allosaurus"; "zero-shot cross-lingual phoneme recognition" | 2026-12-02 |

## 2. Evidence table

| # | Source | Relevant evidence | Limitation | Project implication |
|---|---|---|---|---|
| **A** | **Is there a gap?** | | | |
| 1 | Radford et al. – Whisper [1] | Trained on 680k hours of multilingual audio; robust zero-shot recognition. | No results on lectures or on Hebrew–English code-switching. | A fair general-purpose baseline. |
| 2 | Marmor et al. – ivrit.ai dataset [2]; ivrit.ai model card [3] | 3,300+ hours of Hebrew speech; a Whisper model fine-tuned on thousands of hours of Hebrew, Apache-2.0. The card reports degraded language detection and recommends forcing Hebrew. | General Hebrew content; code-switching and technical terms not discussed. | The strongest baseline. Forcing Hebrew may hurt English terms, so we must check how terms come out. |
| 3 | Google Cloud [4]; Azure [5]; Otter [6], [7] | Google and Azure support Hebrew and offer custom adaptation; Otter lists Hebrew as "coming soon". | Paid and cloud-only; no published accuracy on Hebrew lectures. | A real alternative to compare against, with cost and privacy drawbacks. |
| **B** | **English terms** | | | |
| 4 | Peng et al. – prompting Whisper [8]; OpenAI prompting guide [9] | Prompts adapt Whisper to new tasks, including code-switching; a prompt can fix spellings of terms but is "not especially reliable" and limited to 224 tokens. | Not tested on Hebrew; informal guidance. | Prompting with a course glossary is the cheapest method to try first. |
| 5 | Sun et al. [10]; Li et al. – CB-Whisper [11]; Jogi et al. [12] | Biasing towards a word list improves rare-word recognition; plain prompts are a weak channel, and stronger gains need extra modules or fine-tuning. | Mostly English data; self-reported numbers. | Prompting alone may not be enough – a reason to compare it with fine-tuning. |
| 6 | Hu et al. – LoRA [13]; Song et al. – LoRA-Whisper [14]; PEFT guide [15] | Low-rank adaptation trains ~1% of parameters with quality close to full fine-tuning; on Whisper it improves multilingual recognition. | Evidence is about new languages, not a new domain; free-GPU feasibility not documented. | Light fine-tuning is plausible but unproven for our case; must be tested early. |
| 7 | Rosehill – Whisper-Hebrish [16] | ~3.6 hours of Hebrew–English speech raised recall of unseen terms from 36.7% to 53.2%. | One speaker, author-reported. | Weak but direct sign that a few hours of data can help. |
| 8 | Chen et al. – HyPoradise [17]; Naderi et al. [18] | Correcting recognizer output lowers error rates; without confidence filtering, correction can damage correct text. | English benchmarks; risk of invented words. | Correction should be limited to a known term list and low-confidence spans. |
| **C** | **Hebrew terms** | | | |
| 9 | Academy of the Hebrew Language – terminology [19]–[21] | Official Hebrew–English dictionaries for machine learning (2004) and neural networks (2011); "confusion matrix" = "מטריצת ערפול". | Small and old (no accuracy, precision, recall, overfitting); no export; all rights reserved. | Usable as a seed and citation only. Lecturers say "מטריצת הבלבול", so each concept needs several Hebrew variants collected from lectures. |
| 10 | De Cao et al. – mGENRE [22] | Links mentions in many languages to one language-independent concept. | Wikipedia entities, heavy models. | Supports the idea of linking Hebrew and English mentions to one concept ID; a small course lexicon is enough for us. |
| **D** | **Spoken language** | | | |
| 11 | Aguilar et al. – LinCE [23] | Benchmark for code-switched text, including language identification. | Text only; no Hebrew. | A text-only language decision is a reasonable baseline. |
| 12 | Dhawan et al. [24] | A recognizer that outputs a language label per token, 98%+ accurate on spoken-language ID. | English–Hindi/Spanish; not tested on loanwords. | A label based on the written script shows what the model wrote, not what was said – loanwords need another signal. |
| 13 | Li et al. – Allosaurus [25], [26] | Universal phone recognizer that can be restricted to one language's sounds, with approximate timestamps. | No Hebrew evaluation; GPL-3.0 licence. | A cheap acoustic signal: compare how well a word's audio fits English vs Hebrew sounds. |
| 14 | Xu et al. [27]; wav2vec2 phoneme model [28] | Phone recognition that works on unseen languages; Apache-2.0. | No Hebrew results. | An alternative acoustic signal to test against Allosaurus. |

## 3. Synthesis by theme

**A. The gap is real but must be measured.** Sources [1]–[3] agree that Whisper is robust and that ivrit.ai greatly improved Hebrew, yet none evaluates CS terminology or code-switching, and the ivrit.ai card warns about language detection [3]. Commercial services [4]–[7] support Hebrew but are paid, cloud-based and unmeasured on lectures. The project's niche exists, but if ivrit.ai already handles terms well, the contribution shrinks – so the first experiment measures the baseline.

**B. English terms: sources disagree on how far cheap methods go.** Prompting is cheap and helps spelling [8], [9], but several papers find the prompt a weak channel [10]–[12]. Fine-tuning is well grounded [13]–[15] and one weak source shows gains from a few hours [16], but no study covers adapting to a domain within Hebrew. Correction after recognition works if it is constrained [17], [18]. Comparing the three is therefore a genuine open question.

**C. Hebrew terms: the resource is thin, so the lexicon is ours to build.** The official terminology [19]–[21] is small, old and differs from lecturers' usage. Concept linking across languages is an established idea [22], but nothing covers Hebrew lecture terminology. Building and evaluating a course lexicon with Hebrew variants is part of the contribution.

**D. Spoken language: the parts exist, the combination does not.** Language identification is standard for text and speech [23], [24], and phone recognizers give a per-word acoustic signal [25]–[28]. No source tests whether pronunciation beats text context for Hebrew loanwords and homophones. This is the most uncertain – and most original – part of the project.

## 4. Alternatives

| Option | Core fit | Main cost or risk | Evidence needed |
|---|---|---|---|
| A. Current process: re-watch recordings, friends' notes | Low: slow, incomplete, terms missing | Student time; uneven quality | Short survey of 5–10 classmates |
| B. Commercial ASR (Google, Azure) with custom vocabulary | Medium: Hebrew supported | Cost, privacy of lecture audio; no Hebrew-term handling | Optional comparison on a short sample |
| C. ivrit.ai model as is | High for Hebrew; unknown for terms | May already be good enough | Baseline measurement on a sample |
| D. C + term layer only (lexicon, linking, rendering), no recognizer adaptation | Medium–high: covers Hebrew terms | English terms stay garbled if the recognizer fails | Baseline term errors on a sample |
| E. C + recognizer adaptation + term layer | Highest if both parts work | Largest effort: annotation, training, acoustic experiment | Feasibility experiment on a 20-minute sample |

## 5. Justified choice

We choose **option E, built on C, with D as the fallback.**

- **Main benefit:** it addresses all three kinds of terminology the lecturer pointed out, with free and reproducible tools.
- **Accepted cost:** hand transcription and term annotation of a test set, and a limited fine-tuning budget on free GPUs.
- **Conditions to reconsider:** if the baseline already gets English terms right (for example term recall of 90% or more), we drop recognizer adaptation and focus on the term layer (option D); if the acoustic signal does not beat the text-only decision on the sample, we report it as a negative result and keep the text-only decision.

## 6. Contribution and baseline

**What we will investigate and build.**

1. A comparison of three low-cost ways to recognize English terms in Hebrew lectures: prompting, light fine-tuning and constrained correction.
2. A bilingual course lexicon (about 200 ML concepts with Hebrew, English and loanword forms) and a method to detect and link term mentions, including ambiguous ones.
3. A per-word decision whether a loanword or homophone was spoken in Hebrew or English, using pronunciation.
4. An annotated test set of ML lectures to measure all of the above.

**Baselines.** For 1: Whisper and ivrit.ai without changes. For 2: exact dictionary lookup without context. For 3: a text-only decision.

**Fair evaluation conditions.** Same audio and the same text normalization for every system; test lectures and lecturers kept apart from any training data; the term list fixed before the test set is examined; results reported with confidence intervals because the test set is small.

**Hypotheses that the experiments could refute.**
- *H1:* light fine-tuning improves recall of English terms by at least 10 points over the baseline without raising the overall error rate.
- *H2:* prompting alone achieves less than half of that gain.
- *H3:* on loanwords and homophones, adding pronunciation improves the language decision by at least 10 points over text only.

## 7. Implications for the next stages and open uncertainties

- **Requirements (class 6):** term classes (English / Hebrew / loanword), the rendering policy and measurable targets follow from themes C and D.
- **Design (class 8):** the order of decisions – measure the baseline first, then adapt – follows from theme A.
- **Feasibility experiment (before class 6):** record 20 minutes of an ML lecture, transcribe and annotate it by hand, run the baselines, and try one acoustic method on the loanwords.
- **Open uncertainties:** actual baseline error rates on lectures (leaderboard not readable to us); whether fine-tuning fits on a free GPU; whether the phone recognizers [25]–[28] handle Hebrew; Academy entries for accuracy and precision; lecturers' consent to record.
- **Ethics and licensing:** recordings only with the lecturer's consent, kept private; Academy terminology cited, not redistributed; model licences checked per model.

## 8. References (IEEE style; [1]–[18] opened 2026-11-27, [19]–[28] opened 2026-12-02)

[1] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," *arXiv:2212.04356*, 2022. https://arxiv.org/abs/2212.04356

[2] Y. Marmor, K. Misgav, and Y. Lifshitz, "ivrit.ai: A comprehensive dataset of Hebrew speech for AI research and development," *arXiv:2307.08720*, 2023. https://arxiv.org/abs/2307.08720

[3] ivrit.ai, "ivrit-ai/whisper-large-v3-turbo" (model card), Hugging Face, 2025. https://huggingface.co/ivrit-ai/whisper-large-v3-turbo

[4] Google Cloud, "Speech-to-Text supported languages." https://docs.cloud.google.com/speech-to-text/docs/speech-to-text-supported-languages

[5] Microsoft, "Language and voice support for the Speech service." https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=stt

[6] Otter.ai, "Otter.ai announces its biggest multilingual leap yet: 27 new languages and multilingual capabilities," Otter.ai blog, Nov. 10, 2026. https://otter.ai/blog/otter-ai-announces-its-biggest-multilingual-leap-yet-27-new-languages-and-multilingual-capabilities

[7] L. Forristal, "Otter AI can now follow conversations across 30+ languages," TechCrunch, Nov. 9, 2026. https://techcrunch.com/2026/11/09/otter-ai-can-now-follow-conversations-across-30-languages/

[8] P. Peng, B. Yan, S. Watanabe, and D. Harwath, "Prompting the hidden talent of web-scale speech models for zero-shot task generalization," in *Proc. Interspeech*, 2023. https://arxiv.org/abs/2305.11095

[9] OpenAI, "Whisper prompting guide," OpenAI Cookbook (archived). https://developers.openai.com/cookbook/examples/whisper_prompting_guide

[10] G. Sun, X. Zheng, C. Zhang, and P. C. Woodland, "Can contextual biasing remain effective with Whisper and GPT-2?," in *Proc. Interspeech*, 2023. https://arxiv.org/abs/2306.01942

[11] Y. Li et al., "CB-Whisper: Contextual biasing Whisper using open-vocabulary keyword-spotting," in *Proc. LREC-COLING*, 2024, pp. 2941–2946. https://aclanthology.org/2024.lrec-main.262/

[12] Y. Jogi, V. Aggarwal, S. S. Nair, Y. Verma, and A. Kubba, "Improving rare-word recognition of Whisper in zero-shot settings," *arXiv:2502.11572*, 2025. https://arxiv.org/abs/2502.11572

[13] E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," *arXiv:2106.09685*, 2021. https://arxiv.org/abs/2106.09685

[14] Z. Song, J. Zhuo, Y. Yang, Z. Ma, S. Zhang, and X. Chen, "LoRA-Whisper: Parameter-efficient and extensible multilingual ASR," *arXiv:2406.06619*, 2024. https://arxiv.org/abs/2406.06619

[15] Hugging Face, "int8 training for automatic speech recognition," PEFT documentation. https://huggingface.co/docs/peft/main/en/task_guides/int8-asr

[16] D. Rosehill, "Whisper-Hebrish" (model card), Hugging Face, 2025. https://huggingface.co/danielrosehill/Whisper-Hebrish

[17] C. Chen, Y. Hu, C.-H. H. Yang, S. M. Siniscalchi, P.-Y. Chen, and E. S. Chng, "HyPoradise: An open baseline for generative speech recognition with large language models," in *NeurIPS Datasets and Benchmarks*, 2023. https://arxiv.org/abs/2309.15701

[18] M. Naderi, E. Hermann, A. Nanchen, S. Hovsepyan, and M. Magimai.-Doss, "Towards interfacing large language models with ASR systems using confidence measures and prompting," in *Proc. Interspeech*, 2024, pp. 2980–2984. https://arxiv.org/abs/2407.21414

[19] Academy of the Hebrew Language, "Dictionaries" (terminology database index). https://terms.hebrew-academy.org.il/Millonim

[20] Academy of the Hebrew Language, "Machine learning" (למידת מכונה) terminology dictionary, 2004. https://terms.hebrew-academy.org.il/Millonim/ShowMillon?KodMillon=235

[21] Academy of the Hebrew Language, "Neural networks" (רשתות עצביות) terminology dictionary, 2011. https://terms.hebrew-academy.org.il/Millonim/ShowMillon?KodMillon=322

[22] N. De Cao et al., "Multilingual autoregressive entity linking," *Trans. ACL*, vol. 10, pp. 274–290, 2022. https://aclanthology.org/2022.tacl-1.16/

[23] G. Aguilar, S. Kar, and T. Solorio, "LinCE: A centralized benchmark for linguistic code-switching evaluation," in *Proc. LREC*, 2020, pp. 1803–1813. https://aclanthology.org/2020.lrec-1.223/

[24] K. Dhawan, D. Rekesh, and B. Ginsburg, "Unified model for code-switching speech recognition and language identification based on a concatenated tokenizer," *arXiv:2306.08753*, 2023. https://arxiv.org/abs/2306.08753

[25] X. Li et al., "Universal phone recognition with a multilingual allophone system," in *Proc. ICASSP*, 2020. https://arxiv.org/abs/2002.11800

[26] X. Li, "allosaurus," GitHub repository. https://github.com/xinjli/allosaurus

[27] Q. Xu, A. Baevski, and M. Auli, "Simple and effective zero-shot cross-lingual phoneme recognition," *arXiv:2109.11680*, 2021. https://arxiv.org/abs/2109.11680

[28] Meta AI, "facebook/wav2vec2-xlsr-53-espeak-cv-ft" (model card), Hugging Face. https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft
