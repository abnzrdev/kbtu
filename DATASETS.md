# Datasets

On `shk` (`univer-gpu6`, user `abe`, two NVIDIA A10, 1.8 T free).
Root: `/home/abe/datasets`.

Week 02 downloads finished 2026-09-28. `STATUS=ready`.

| Folder | Source | On disk | Use |
|---|---|---|---|
| `issai-ksc2/extracted/ISSAI_KSC2/{Train,Dev,Test}` | [issai/Kazakh_Speech_Corpus_2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2) | 79 GB unpacked + 76 GB parts | Kazakh ASR. Keep Test unseen. |
| `speechocean762/data/*.parquet` | [mispeech/speechocean762](https://huggingface.co/datasets/mispeech/speechocean762) | 615 MB | Learner English scores. |
| `l2-arctic/*.zip` | [chikingsley/l2-arctic-release-v5.0](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0) | 7.1 GB zipped | Phone errors. Non-commercial. Still zipped. |
| `issai-english/ISSAI_CV_330.tar.gz` | [issai/Multilingual_Speech_Dataset](https://huggingface.co/datasets/issai/Multilingual_Speech_Dataset) | 30 GB archive | ISSAI English. Still packed. |

`issai-ksc2/parts` can be deleted after we trust the extract — that frees ~76 GB.

## Check

```bash
ssh shk
python3 ~/kbtu/scripts/status.py
```

Re-download only if something is missing:

```bash
bash scripts/download_ksc2.sh
bash scripts/download_extra.sh
```

## Later

| Set | When | Why |
|---|---|---|
| `classroom/` | week 03 | Pause / switch / said-badly labels |
| Common Voice kk+en | if needed | Extra read speech |
| FLEURS / CoVoST 2 | eval | kk–en transfer |
| OPUS / Tatoeba / [issai/kazparc](https://huggingface.co/datasets/issai/kazparc) | week 09 | Practice-item text |

## Cite

Mussakhojayeva, S., Khassanov, Y., Varol, H. A. *KSC2: An Industrial-Scale Open-Source Kazakh Speech Corpus.* Interspeech 2022, pp. 1367–1371. DOI [10.21437/Interspeech.2022-421](https://doi.org/10.21437/Interspeech.2022-421). GitHub [IS2AI/Kazakh_ASR](https://github.com/IS2AI/Kazakh_ASR).

Zhang et al. *speechocean762.* Interspeech 2021.

Zhao et al. *L2-ARCTIC.* SLT 2018. Non-commercial.
