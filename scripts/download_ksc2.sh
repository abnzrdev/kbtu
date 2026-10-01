#!/bin/bash
# Download ISSAI Kazakh Speech Corpus 2 (KSC2) from Hugging Face, then unpack it.
set -u
set -o pipefail

ROOT="$HOME/datasets/issai-ksc2"
PARTS_DIR="$ROOT/parts"
EXTRACT_DIR="$ROOT/extracted"
LOG="$ROOT/download.log"
STATUS="$ROOT/STATUS"
BASE="https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2/resolve/main"

mkdir -p "$PARTS_DIR" "$EXTRACT_DIR"
cd "$PARTS_DIR"
exec >>"$LOG" 2>&1

echo "=== start $(date -Is) host=$(hostname) ==="
echo "running" >"$STATUS"

download_part() {
  local name="$1"
  local expect="$2"
  local file="ISSAI_KSC2.tar.gz.${name}"
  local url="${BASE}/${file}"
  local attempt=1
  local actual=0

  while true; do
    actual=0
    if [[ -f "$file" ]]; then
      actual=$(stat -c%s "$file")
    fi
    if [[ "$actual" == "$expect" ]]; then
      echo "$(date -Is) ${file} complete ${actual}"
      return 0
    fi
    if [[ "$actual" -gt "$expect" ]]; then
      echo "$(date -Is) ${file} larger than expected (${actual} > ${expect}), restarting"
      rm -f "$file"
      actual=0
    fi
    echo "$(date -Is) ${file} attempt ${attempt} have ${actual} / ${expect}"
    curl -L --fail --retry 5 --retry-delay 5 \
      -C - \
      --connect-timeout 30 \
      --speed-time 180 --speed-limit 10240 \
      -o "$file" "$url" || echo "$(date -Is) curl exit $? for ${file}"
    actual=0
    if [[ -f "$file" ]]; then
      actual=$(stat -c%s "$file")
    fi
    if [[ "$actual" == "$expect" ]]; then
      echo "$(date -Is) ${file} complete ${actual}"
      return 0
    fi
    attempt=$((attempt + 1))
    if [[ "$attempt" -gt 40 ]]; then
      echo "$(date -Is) FAILED ${file} stuck at ${actual}"
      echo "failed ${file}" >"$STATUS"
      return 1
    fi
    sleep 15
  done
}

download_part partaa 8388608000 || exit 1
download_part partab 8388608000 || exit 1
download_part partac 8388608000 || exit 1
download_part partad 8388608000 || exit 1
download_part partae 8388608000 || exit 1
download_part partaf 8388608000 || exit 1
download_part partag 8388608000 || exit 1
download_part partah 8388608000 || exit 1
download_part partai 8388608000 || exit 1
download_part partaj 5311650212 || exit 1

echo "downloaded" >"$STATUS"
echo "=== all parts ok $(date -Is), extracting ==="
echo "extracting" >"$STATUS"

cat \
  ISSAI_KSC2.tar.gz.partaa \
  ISSAI_KSC2.tar.gz.partab \
  ISSAI_KSC2.tar.gz.partac \
  ISSAI_KSC2.tar.gz.partad \
  ISSAI_KSC2.tar.gz.partae \
  ISSAI_KSC2.tar.gz.partaf \
  ISSAI_KSC2.tar.gz.partag \
  ISSAI_KSC2.tar.gz.partah \
  ISSAI_KSC2.tar.gz.partai \
  ISSAI_KSC2.tar.gz.partaj \
  | tar -xzf - -C "$EXTRACT_DIR"

echo "=== extract done $(date -Is) ==="
echo "ready" >"$STATUS"
du -sh "$ROOT" "$PARTS_DIR" "$EXTRACT_DIR"
find "$EXTRACT_DIR" -maxdepth 2 -type d | head -n 40
echo "=== finished $(date -Is) ==="
