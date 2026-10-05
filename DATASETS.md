# Datasets

On `shk` (`univer-gpu6`, user `abe`, two NVIDIA A10).
Root: `/home/abe/datasets`.

Week 02 downloads finished 2026-09-28. `STATUS=ready`. **Do not redownload.**

| Folder | Source | On disk | Use |
|---|---|---|---|
| `issai-ksc2/extracted/ISSAI_KSC2/Train` | [issai/Kazakh_Speech_Corpus_2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2) | part of 79 GB unpacked | Kazakh ASR **training / adaptation** only |
| `issai-ksc2/extracted/ISSAI_KSC2/Dev` | same | part of unpacked set | Development, model comparison, **WER** |
| `issai-ksc2/extracted/ISSAI_KSC2/Test` | same | part of unpacked set | **Final evaluation once.** Do not train or tune here |
| `speechocean762/data/*.parquet` | [mispeech/speechocean762](https://huggingface.co/datasets/mispeech/speechocean762) | 615 MB | Learner-English experiments |
| `l2-arctic/*.zip` | [chikingsley/l2-arctic-release-v5.0](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0) | 7.1 GB zipped | Learner-English experiments. Non-commercial. Still zipped |
| `issai-english/ISSAI_CV_330.tar.gz` | [issai/Multilingual_Speech_Dataset](https://huggingface.co/datasets/issai/Multilingual_Speech_Dataset) | 30 GB archive | Extra English if needed. Still packed |
| `classroom/` or `demo/` | our two-person sessions (including Google Meet) | not yet | **End-to-end MVP tests only.** Not large-scale ASR training |

`issai-ksc2/parts` can be deleted after we trust the extract — that frees ~76 GB.

KSC2 clips are already paired (`id.flac` + `id.txt`). Manifests are enough; do not rebuild the corpus.

## How each set is used

**ASR (models and WER).** Train/adapt Kazakh on KSC2 Train. Compare checkpoints on KSC2 Dev with WER. Run KSC2 Test once at the end. SpeechOcean762 and L2-ARCTIC are for learner-English experiments (timestamps, fillers, English WER). They are not a substitute for two-speaker diarization.

**Application (who is stuck, and why).** Public corpora are mostly single-speaker read or broadcast speech. The product is a **two-person** English-learning conversation. That needs a small `classroom/` or `demo/` folder: we record ourselves (or export a Meet call), assume exactly two speakers, and run the full pipeline.

Large-scale classroom annotation (pause/switch labels on hours of real class audio) is **dropped**. The demo set is small on purpose: enough to see Speaker A vs Speaker B events, not enough to train ASR.

## Check

```bash
ssh shk
python3 ~/kbtu/scripts/status.py
```

Re-download **only** if something is missing:

```bash
bash scripts/download_ksc2.sh
bash scripts/download_extra.sh
```

## Later (not MVP)

| Set | When | Why |
|---|---|---|
| Common Voice kk+en | if needed | Extra read speech |
| FLEURS / CoVoST 2 | eval | kk–en transfer |
| OPUS / Tatoeba / [issai/kazparc](https://huggingface.co/datasets/issai/kazparc) | after bottleneck lists | Practice-item text |

## Cite

Mussakhojayeva, S., Khassanov, Y., Varol, H. A. *KSC2: An Industrial-Scale Open-Source Kazakh Speech Corpus.* Interspeech 2022, pp. 1367–1371. DOI [10.21437/Interspeech.2022-421](https://doi.org/10.21437/Interspeech.2022-421). GitHub [IS2AI/Kazakh_ASR](https://github.com/IS2AI/Kazakh_ASR).

Zhang et al. *speechocean762.* Interspeech 2021.

Zhao et al. *L2-ARCTIC.* SLT 2018. Non-commercial.
