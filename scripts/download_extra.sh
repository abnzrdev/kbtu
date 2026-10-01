#!/bin/bash
set -u
ROOT="$HOME/datasets"
LOG="$ROOT/extra-download.log"
STATUS="$ROOT/extra-download.status"
mkdir -p "$ROOT"
exec >>"$LOG" 2>&1
echo "=== start $(date -Is) ==="
echo running >"$STATUS"
dl() {
  local url="$1" rel="$2" expect="$3"
  local dest="$ROOT/$rel"
  mkdir -p "$(dirname "$dest")"
  local attempt=1 actual=0
  while true; do
    actual=0
    if [[ -f "$dest" ]]; then actual=$(stat -c%s "$dest"); fi
    if [[ "$actual" == "$expect" ]]; then
      echo "$(date -Is) OK $rel"
      return 0
    fi
    if [[ "$actual" -gt "$expect" ]]; then
      echo "$(date -Is) too big $rel, restart"
      rm -f "$dest"
    fi
    echo "$(date -Is) $rel attempt $attempt have $actual / $expect"
    curl -L --fail --retry 5 --retry-delay 5 -C - --connect-timeout 30 --speed-time 180 --speed-limit 10240 -o "$dest" "$url" || echo "$(date -Is) curl exit $? $rel"
    actual=0
    if [[ -f "$dest" ]]; then actual=$(stat -c%s "$dest"); fi
    if [[ "$actual" == "$expect" ]]; then
      echo "$(date -Is) OK $rel"
      return 0
    fi
    attempt=$((attempt + 1))
    if [[ "$attempt" -gt 40 ]]; then
      echo "$(date -Is) FAILED $rel"
      echo "failed $rel" >"$STATUS"
      return 1
    fi
    sleep 10
  done
}
dl "https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/data/train-00000-of-00001.parquet" "speechocean762/data/train-00000-of-00001.parquet" 332843486
dl "https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/data/test-00000-of-00001.parquet" "speechocean762/data/test-00000-of-00001.parquet" 311543671
dl "https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/README.md" "speechocean762/README.md" 7548
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/.gitattributes" "l2-arctic/.gitattributes" 2551
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/ABA.zip" "l2-arctic/ABA.zip" 349450469
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/ASI.zip" "l2-arctic/ASI.zip" 252835922
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/BWC.zip" "l2-arctic/BWC.zip" 354595346
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/EBVS.zip" "l2-arctic/EBVS.zip" 283108726
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/ERMS.zip" "l2-arctic/ERMS.zip" 342407125
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/HJK.zip" "l2-arctic/HJK.zip" 267841281
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/HKK.zip" "l2-arctic/HKK.zip" 322229249
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/HQTV.zip" "l2-arctic/HQTV.zip" 324342162
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/LICENSE" "l2-arctic/LICENSE" 19342
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/LXC.zip" "l2-arctic/LXC.zip" 337997990
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/MBMPS.zip" "l2-arctic/MBMPS.zip" 371611366
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/NCC.zip" "l2-arctic/NCC.zip" 318712266
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/NJS.zip" "l2-arctic/NJS.zip" 269707138
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/PNV.zip" "l2-arctic/PNV.zip" 318888354
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/PROMPTS" "l2-arctic/PROMPTS" 77059
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/README.md" "l2-arctic/README.md" 1984
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/README.original.md" "l2-arctic/README.original.md" 11919
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/README.pdf" "l2-arctic/README.pdf" 116536
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/RRBI.zip" "l2-arctic/RRBI.zip" 291175015
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/SKA.zip" "l2-arctic/SKA.zip" 237107659
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/SVBI.zip" "l2-arctic/SVBI.zip" 243183025
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/THV.zip" "l2-arctic/THV.zip" 322875956
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/TLV.zip" "l2-arctic/TLV.zip" 350502173
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/TNI.zip" "l2-arctic/TNI.zip" 267374267
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/TXHC.zip" "l2-arctic/TXHC.zip" 302853365
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/YBAA.zip" "l2-arctic/YBAA.zip" 327984671
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/YDCK.zip" "l2-arctic/YDCK.zip" 358685931
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/YKWK.zip" "l2-arctic/YKWK.zip" 313929213
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/ZHAA.zip" "l2-arctic/ZHAA.zip" 282235574
dl "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/suitcase_corpus.zip" "l2-arctic/suitcase_corpus.zip" 111699512
dl "https://huggingface.co/datasets/issai/Multilingual_Speech_Dataset/resolve/main/ISSAI_CV_330.tar.gz" "issai-english/ISSAI_CV_330.tar.gz" 31474925905
dl "https://huggingface.co/datasets/issai/Multilingual_Speech_Dataset/resolve/main/README.md" "issai-english/README.md" 1810
echo ready >"$STATUS"
echo "=== finished $(date -Is) ==="
du -sh "$ROOT/speechocean762" "$ROOT/l2-arctic" "$ROOT/issai-english"
