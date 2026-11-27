# CS-Lecture ASR: Review and Alternatives

**Project:** CS-Lecture ASR: Domain-Adapted Hebrew Transcription for Study
**Team:** [Student A], [Student B]
**Course:** Final Project, Dr. Yair Even-Zohar. Class 4 submission
**Date:** 2026-11-27

---

## 1. Scope and search approach

**Decision questions.** The review supports four design decisions:

1. **Baseline:** Which off-the-shelf models are realistic baselines for Hebrew lecture speech with English CS terms?
2. **Adaptation:** Which cheap adaptation technique is most likely to improve recognition of technical terms: glossary prompting, light LoRA fine-tuning, or glossary-based post-correction?
3. **Feasibility:** Can LoRA fine-tuning of a large Whisper model run on free Colab with a few hours of data?
4. **Alternatives:** Do existing products already solve the problem well enough that the project adds nothing?

**Source selection.** We preferred peer-reviewed papers (Interspeech, NeurIPS, LREC-COLING, ACL), arXiv preprints from known groups, and official documentation or model cards. Vendor marketing pages were used only to answer "is Hebrew supported?". Community model cards are marked as weak evidence. We opened every source and checked its title, authors, year and link.

**Boundaries.** We focus on Whisper-family models, because the ivrit.ai models are built on Whisper. We did not review training ASR models from scratch, streaming ASR, or speaker diarization. The LLM summary step is outside the core contribution and gets one source only.

**Search log** (all searches run on 2026-11-27; arXiv, ACL Anthology, Hugging Face and vendor documentation were opened directly):

| # | Query / location | Date |
|---|---|---|
| Q1 | arXiv 2212.04356 and 2307.08720 (Whisper, ivrit.ai papers) | 2026-11-27 |
| Q2 | huggingface.co/ivrit-ai (models, datasets, leaderboard) | 2026-11-27 |
| Q3 | "Hebrew English code-switching speech recognition dataset paper arXiv" | 2026-11-27 |
| Q4 | "Whisper prompt contextual biasing rare words keyword list arXiv 2024 domain-specific terms" | 2026-11-27 |
| Q5 | "Whisper post-ASR error correction domain terms LLM arXiv generative error correction HyPoradise" | 2026-11-27 |
| Q6 | HF PEFT docs: "int8-asr" task guide; LoRA (arXiv 2106.09685); LoRA-Whisper (arXiv 2406.06619) | 2026-11-27 |
| Q7 | Google Cloud STT and Azure Speech language-support pages; "Otter.ai supported transcription languages Hebrew" | 2026-11-27 |
| Q8 | "HeSum Hebrew abstractive summarization dataset arXiv Paz-Argaman" | 2026-11-27 |

## 2. Evidence table

| # | Source | Relevant evidence | Limitation | Project implication |
|---|---|---|---|---|
| 1 | Radford et al., 2022 (Whisper) [1] | Trained on 680k h of weakly supervised multilingual audio. Strong zero-shot robustness without fine-tuning. | The abstract gives no per-language figures (Hebrew data share not checked here). No evaluation on lectures or code-switching. | Whisper large-v3 is a fair "generic" baseline. Expect weaker Hebrew results than English. |
| 2 | Marmor et al., 2023 (ivrit.ai dataset) [2] | More than 3,300 h of Hebrew speech from over 1,000 speakers, released as raw audio, VAD segments and partial transcripts. Free to use. | Mostly general Hebrew content, not CS lectures. The paper predates the current models. | A Hebrew-specialized starting point exists. Our contribution must be domain adaptation, not "Hebrew ASR" in general. |
| 3 | ivrit.ai `whisper-large-v3-turbo` model card [3] | Fine-tuned from Whisper large-v3-turbo on about 300 h crowd-transcribed audio, 50 h recitals and about 4,700 h Knesset audio. Apache-2.0. Language detection is degraded, so the card says to force Hebrew. | No WER on the card (it points to a leaderboard). Code-switching is not discussed. | This is the strongest baseline. Forcing `language="he"` may hurt English terms. We must measure how terms are written (Hebrew vs Latin script). |
| 4 | Peng et al., 2023 (Prompting Whisper) [4] | Prompt engineering adapts Whisper zero-shot to unseen tasks, including code-switched ASR. Reported gains of 10–45% over default prompts. | Not tested on Hebrew. The code-switching pairs differ from ours. | Prompting is a cheap, legitimate adaptation method that also covers code-switching. It is our technique (1). |
| 5 | OpenAI Whisper prompting guide [5]; faster-whisper [6] | The prompt can fix spellings of names and terms, but it is "not especially reliable". Only the last 224 tokens are used. faster-whisper exposes `initial_prompt` (first window only) and `hotwords`, runs up to 4x faster, and supports int8. | Official but informal guidance. No numbers on a benchmark. | The glossary must be short (≤224 tokens), so we need term selection per course or lecture. faster-whisper makes evaluation runs on Colab practical. |
| 6 | Sun et al., 2023 (TCPGen + Whisper) [7] | Contextual biasing with a 1,000-word list reduces errors on biasing words without changing Whisper weights. The effect is larger on domain-specific data. | Needs extra trained components. English datasets only. | Supports the core claim that biasing helps rare domain terms. It is too heavy for our time budget, so we cite it as an upper-bound idea. |
| 7 | Li et al., 2024 (CB-Whisper) [8]; Jogi et al., 2025 [9] | Keyword spotting plus prompts improves entity recall, including on code-switching data [8]. Plain biasing prompts misalign with Whisper's "previous text" prompt slot. Fine-tuning on a biasing instruction improves rare-word recognition by 45.6% over the baseline method [9]. | Both use their own data. [9] is English only. Numbers are self-reported. | Plain prompt biasing may give only part of the gain. That is a reason to compare it against LoRA rather than assume it is enough. |
| 8 | Hu et al., 2021 (LoRA) [10]; Song et al., 2024 (LoRA-Whisper) [11] | LoRA freezes the base weights and trains low-rank matrices. Far fewer trainable parameters, with quality on par with full fine-tuning. LoRA on Whisper gives 18.5% and 23.0% relative gains for multilingual ASR and language expansion. | [10] covers text models. [11] is a preprint about languages, not domains. | LoRA is a well-grounded way to adapt Whisper with little compute. Applying it to a domain with only a few hours of data is untested, and that is our experiment. |
| 9 | HF PEFT int8 + LoRA ASR guide [12] | A working recipe for Whisper-large with 8-bit loading and LoRA (r=32, q/v projections). About 1% of parameters are trainable. | No VRAM figures. Some APIs are outdated. A T4 GPU is not mentioned explicitly. | This is the starting recipe. Colab feasibility must be shown in a spike early, before we commit to LoRA. |
| 10 | Chen et al., 2023 (HyPoradise) [13]; Naderi et al., 2024 [14] | An LLM can correct ASR N-best output and lower WER [13]. Confidence filtering is needed so the LLM does not damage transcripts that are already correct [14]. | English benchmarks. LLM correction is costly and can hallucinate. | Our technique (3) is a lighter, glossary-constrained cousin. It should change only low-confidence or near-match spans. |
| 11 | Rosehill, 2025 (Whisper-Hebrish model card) [15] | A fine-tune on about 3.6 h of English+Hebrew code-switched speech. Recall of unseen Hebrew terms rose from 36.7% to 53.2%, measured on a term-disjoint test set. | Single speaker, author-reported, small test set (125 utterances), opposite direction (English-matrix speech). | Weak but direct evidence that a few hours of data can move term recall. It also supports a term-disjoint split as a fair test. |
| 12 | Google Cloud STT [16]; Azure Speech [17]; Otter.ai [18], [19] | Google supports Hebrew (`iw-IL`) on Chirp models, with model adaptation on chirp_2/chirp_3. Azure supports `he-IL` and custom speech with audio or plain text. Otter lists Hebrew as "coming soon" (Nov 2026). | Paid, cloud-only, and no published Hebrew lecture accuracy. Phrase-list support for he-IL on Azure is not confirmed. | Generic cloud ASR is a real alternative and must appear as a comparison option. Otter is not usable for Hebrew today. |
| 13 | Paz-Argaman et al., 2024 (HeSum) [20] | A 10k-pair Hebrew abstractive summarization benchmark. Hebrew morphology makes summarization harder. | News domain, not lectures. | A possible reference point for the (non-core) summary step only. |

## 3. Synthesis by theme

**Baselines: strong Hebrew models exist, but none target lectures with CS terms.** Sources [1]–[3] agree that Whisper is robust and that ivrit.ai has substantially improved Hebrew. None evaluates code-switched technical vocabulary. The ivrit.ai card even notes degraded language detection [3]. This gap is the project's niche. It also means the project could fail if ivrit.ai already handles English terms well. We must measure that first.

**Prompt biasing: cheap and supported, but sources disagree on how far it goes.** Peng et al. [4] and the OpenAI guide [5] show that prompts steer spelling and even help code-switching. Sun et al. [7], CB-Whisper [8] and Jogi et al. [9] argue that the plain prompt slot is a weak biasing channel: stronger results need extra modules or fine-tuning. The 224-token limit [5] and the fact that `initial_prompt` only affects the first window in faster-whisper [6] are practical constraints we must design around. For example, we can re-inject the glossary per segment or use `hotwords`.

**Light fine-tuning: grounded in theory, unproven for domains with few hours.** LoRA [10], [11] and the PEFT recipe [12] make training cheap. Most evidence concerns new languages, not a new domain within a language. The only few-hours code-switching evidence [15] is weak. So the real question is whether a few hours of lectures help more than they hurt, for example through overfitting to one lecturer. That is a good experimental question for our project.

**Post-correction: effective but risky.** Sources [13] and [14] agree that correction after ASR can lower WER. They also agree that unconstrained correction can introduce errors. A glossary-constrained, confidence-gated mapper is the conservative version.

**Products.** The products [16]–[19] confirm that Hebrew ASR is a commodity. Domain adaptation for Hebrew is either paid and cloud-locked (Google, Azure) or unavailable (Otter).

## 4. Alternatives

| Option | Core fit | Main cost or risk | Evidence needed |
|---|---|---|---|
| A. Current process: re-watch recordings, friends' notes | Low. Notes are slow, incomplete, and miss terms or timestamps. | High student time. Notes quality varies. | Short survey or time log of 5–10 classmates (minutes spent per lecture hour). |
| B. Generic cloud ASR (Google Chirp / Azure) | Medium. Hebrew is supported, and some adaptation exists. | Cost per hour, privacy of lecture audio, vendor lock-in. Unknown CS-term accuracy. | Run on a 30-minute subset of our test set to compare WER and term recall (optional, if the budget allows). |
| C. Off-the-shelf ivrit.ai Whisper | High for Hebrew, unknown for English terms. | May already be "good enough", which would weaken our contribution. | Baseline WER and term recall on our 3 h test set. |
| D. Our adapted pipeline (ivrit.ai + prompt / LoRA / post-correction) | Highest, if adaptation works. | Labeling effort (test set plus a few training hours). Colab GPU limits. Risk of no significant gain. | Controlled comparison against C on the same test set. Colab LoRA spike. |

## 5. Justified choice

We choose **Option D, built on top of C**.

- **Main benefit:** It targets the specific failure students care about: CS terms. It does so with methods that are free to run and reproducible.
- **Accepted cost:** About 3 h of careful hand transcription for testing plus a few hours for training. The LoRA arm is limited by free Colab.
- **Condition to reconsider:** If the ivrit.ai baseline already reaches term recall ≥90% on our test set, adaptation has little room to help. In that case we pivot the contribution to post-correction and study features (search, summary). If the LoRA spike cannot train large-v3-turbo on Colab within one session, we drop to a smaller model for the LoRA arm only and report it as such.

## 6. Contribution and baseline

**What we implement.** We implement three adaptation arms on a fixed base, ivrit.ai Whisper large-v3(-turbo) via faster-whisper:

1. Glossary prompt biasing (`initial_prompt` / `hotwords`, ≤224 tokens, per course).
2. LoRA fine-tuning on a few hours of transcribed lectures (PEFT recipe [12]).
3. Glossary post-correction: fuzzy or phonetic matching of transcript spans to glossary terms, gated by confidence.

We also test combinations (1+3, 2+3).

**Baselines.** OpenAI Whisper large-v3 and ivrit.ai Whisper (no adaptation), with the same decoding settings.

**Fair evaluation conditions.**

- 3 h test set, at least 3 lecturers and at least 2 courses. It is disjoint from training by lecture and, where possible, by lecturer. We report a held-out-lecturer split separately.
- The glossary is built from course materials (syllabus, slides) before we look at test transcripts. We report recall separately for terms that also appear in the LoRA training data and for unseen terms, following the term-disjoint idea in [15].
- One text normalization for all systems (punctuation, niqqud, Latin vs Hebrew-script terms). We accept agreed spelling variants of each term, which are listed in advance.
- Metrics: WER (overall) and glossary term recall. We report bootstrap confidence intervals over segments.

**Refutable hypothesis.** *H1:* LoRA adaptation on ≤5 h of lectures improves glossary term recall by at least 10 percentage points over the unadapted ivrit.ai baseline, without increasing overall WER by more than 1 point absolute, on lecturers not seen in training. *H2:* Prompt biasing alone achieves less than half of LoRA's term-recall gain. Either hypothesis is refuted if the confidence intervals overlap with zero gain, or if the order is reversed.

## 7. Implications and limitations

- **Measurement is the hardest part.** Hebrew prefixes attach to words, and English terms may be written in either script. Both can inflate or hide errors. The normalization rules are part of the method and must be fixed early.
- **Small data.** 3 h of test data and a few training hours limit statistical power. We report confidence intervals rather than claim small differences.
- **Generalization.** Gains may be lecturer- or course-specific. The held-out-lecturer split tests this, but 3+ lecturers is still a small sample.
- **Open uncertainties.** We could not read the actual WER values on the ivrit.ai leaderboard (the page did not render for us). Phrase-list support for Hebrew on Azure is not confirmed. We do not know whether `hotwords` behaves differently from `initial_prompt` on Hebrew models. We found no peer-reviewed Hebrew–English code-switching ASR dataset. The CS-FLEURS code-switching dataset (arXiv:2509.14161) does not list Hebrew in its abstract, so we did not use it.
- **Ethics and licensing.** Lecture recordings need the lecturer's consent. Model licenses (Apache-2.0 for the ivrit.ai turbo card) allow research use, and dataset terms must be checked per dataset.

## 8. References (IEEE style; all links opened 2026-11-27)

[1] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," *arXiv:2212.04356*, 2022. https://arxiv.org/abs/2212.04356

[2] Y. Marmor, K. Misgav, and Y. Lifshitz, "ivrit.ai: A comprehensive dataset of Hebrew speech for AI research and development," *arXiv:2307.08720*, 2023. https://arxiv.org/abs/2307.08720

[3] ivrit.ai, "ivrit-ai/whisper-large-v3-turbo" (model card), Hugging Face, 2025. https://huggingface.co/ivrit-ai/whisper-large-v3-turbo

[4] P. Peng, B. Yan, S. Watanabe, and D. Harwath, "Prompting the hidden talent of web-scale speech models for zero-shot task generalization," in *Proc. Interspeech*, 2023. https://arxiv.org/abs/2305.11095

[5] OpenAI, "Whisper prompting guide," OpenAI Cookbook (archived). https://developers.openai.com/cookbook/examples/whisper_prompting_guide

[6] SYSTRAN, "faster-whisper," GitHub repository. https://github.com/SYSTRAN/faster-whisper

[7] G. Sun, X. Zheng, C. Zhang, and P. C. Woodland, "Can contextual biasing remain effective with Whisper and GPT-2?," in *Proc. Interspeech*, 2023. https://arxiv.org/abs/2306.01942

[8] Y. Li et al., "CB-Whisper: Contextual biasing Whisper using open-vocabulary keyword-spotting," in *Proc. LREC-COLING*, 2024, pp. 2941–2946. https://aclanthology.org/2024.lrec-main.262/

[9] Y. Jogi, V. Aggarwal, S. S. Nair, Y. Verma, and A. Kubba, "Improving rare-word recognition of Whisper in zero-shot settings," *arXiv:2502.11572*, 2025 (comments state: accepted at IEEE SLT 2024). https://arxiv.org/abs/2502.11572

[10] E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," *arXiv:2106.09685*, 2021. https://arxiv.org/abs/2106.09685

[11] Z. Song, J. Zhuo, Y. Yang, Z. Ma, S. Zhang, and X. Chen, "LoRA-Whisper: Parameter-efficient and extensible multilingual ASR," *arXiv:2406.06619*, 2024. https://arxiv.org/abs/2406.06619

[12] Hugging Face, "int8 training for automatic speech recognition," PEFT documentation. https://huggingface.co/docs/peft/main/en/task_guides/int8-asr

[13] C. Chen, Y. Hu, C.-H. H. Yang, S. M. Siniscalchi, P.-Y. Chen, and E. S. Chng, "HyPoradise: An open baseline for generative speech recognition with large language models," in *NeurIPS Datasets and Benchmarks*, 2023. https://arxiv.org/abs/2309.15701

[14] M. Naderi, E. Hermann, A. Nanchen, S. Hovsepyan, and M. Magimai.-Doss, "Towards interfacing large language models with ASR systems using confidence measures and prompting," in *Proc. Interspeech*, 2024, pp. 2980–2984. https://arxiv.org/abs/2407.21414

[15] D. Rosehill, "Whisper-Hebrish" (model card, superseded prototype), Hugging Face, 2025. https://huggingface.co/danielrosehill/Whisper-Hebrish

[16] Google Cloud, "Speech-to-Text supported languages." https://docs.cloud.google.com/speech-to-text/docs/speech-to-text-supported-languages

[17] Microsoft, "Language and voice support for the Speech service." https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=stt

[18] Otter.ai, "Otter.ai announces its biggest multilingual leap yet: 27 new languages and multilingual capabilities," Otter.ai blog, Nov. 10, 2026. https://otter.ai/blog/otter-ai-announces-its-biggest-multilingual-leap-yet-27-new-languages-and-multilingual-capabilities

[19] L. Forristal, "Otter AI can now follow conversations across 30+ languages," TechCrunch, Nov. 9, 2026. https://techcrunch.com/2026/11/09/otter-ai-can-now-follow-conversations-across-30-languages/

[20] T. Paz-Argaman, I. Mondshine, A. Achi Mordechai, and R. Tsarfaty, "HeSum: A novel dataset for abstractive text summarization in Hebrew," in *Findings of ACL*, 2024, pp. 6378–6388. https://aclanthology.org/2024.findings-acl.381/
