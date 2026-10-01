# KBTU

**Kazakh–British Translation Utility.** Group NLP project.

Learners do not fail on every word. Easy words come out. Bottleneck words cause a pause, a switch into Kazakh, or a bad attempt. We transcribe classroom speech and keep only those gaps for practice.

```
speech → transcript → filter (pause / switch / said badly) → ranked list → drills
```

English ASR: Whisper. Kazakh ASR: adapt on KSC2. Labels for bottlenecks: our own classroom audio.

## This machine vs `shk`

| | Laptop | `shk` (`ssh shk`) |
|---|---|---|
| This repo | yes | clone it there too |
| Datasets | no | `/home/abe/datasets` |
| GPUs | no | two NVIDIA A10 |

`shk` is `192.168.124.26`, user `abe`. You have to be on that LAN.

## Week 02 — already on `shk`

```
/home/abe/datasets/issai-ksc2/extracted/ISSAI_KSC2/{Train,Dev,Test}   79 GB
/home/abe/datasets/speechocean762                                    615 MB
/home/abe/datasets/l2-arctic                                         7.1 GB (still zip)
/home/abe/datasets/issai-english/ISSAI_CV_330.tar.gz                 30 GB (still tar)
```

```bash
ssh shk
cd ~/kbtu
python3 scripts/status.py
```

Scripts that did the pull live in `scripts/`. Do not run them again unless a folder is missing.

## Docs

- [PLAN.md](PLAN.md) — 13 weeks
- [DATASETS.md](DATASETS.md) — sources, splits, citations
- `slides/` — class decks

## License

Code in this repo: MIT. The corpora keep their own licenses. KSC2 is CC BY 4.0 — cite the Interspeech 2022 paper if we use it.
