# 13-week plan

KBTU = Kazakh–British Translation Utility.
Classroom NLP: transcribe speech, keep only the words that stop a learner.

We are in **week 02**. Data lives on `shk`, not on a laptop.

| Week | Title | What we do |
|------|--------|------------|
| 01 | Scope the use-case | Bottlenecks: pause, Kazakh switch, said badly. |
| 02 | Pull public datasets | KSC2 + learner-English sets onto `/home/abe/datasets`. |
| 03 | Record classroom speech | Our gold set. Label pauses and kk↔en switches. |
| 04 | Speech-to-text | Whisper for English. Adapt Kazakh on KSC2 train. |
| 05 | Pause and hesitation | Word times + fillers (`uh`, `эм`). |
| 06 | Code-switch detect | Token language ID, English → Kazakh mid-sentence. |
| 07 | Extract bottleneck words | Lemmas the speaker could not produce. |
| 08 | Rank what to practice | Error rate × rarity. Short list only. |
| 09 | Generate kk–en drills | OPUS / Tatoeba / KazParC for the practice items. |
| 10 | Class prototype | Audio in → ranked list out. |
| 11 | Pilot one session | One real class recording. |
| 12 | Evaluate and refine | WER on KSC2 test, code-switch F1, pause precision. |
| 13 | Final demo and report | Cite KSC2. Show the practice list. |

## Rules we already decided

- Train on KSC2 **train**. Tune on **valid**. Score once on **test**.
- KSC2 has Kazakh–Russian mixing. Our labels are Kazakh–English. Do not pretend they are the same.
- Pauses, switches, and unknown words are labeled on **our** classroom audio, not on KSC2.
- Whisper covers ordinary English. KSC2 exists because Whisper is weak on Kazakh.
