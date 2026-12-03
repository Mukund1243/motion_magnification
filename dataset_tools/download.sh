#!/bin/bash
# Download every row of manifest.tsv into $ROOT, smallest first, one file at a time.
# Per file: curl resume -> size check -> md5/sha256 check (when the manifest has one)
#           -> .zip: CRC test, extract next to it, delete the zip.
# Safe to re-run: finished files (or zips already extracted, marked by <zip>.extracted) are skipped.
set -uo pipefail
ROOT="${ROOT:-/Volumes/Expansion/motion magnification}"
HERE="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${1:-$HERE/manifest.tsv}"
export SSL_CERT_FILE=/etc/ssl/cert.pem
FAILED=0
LOCK="$ROOT/_logs/download.lock"   # one downloader at a time: two writers appending to one .part corrupt it
mkdir -p "$ROOT/_logs"
if ! mkdir "$LOCK" 2>/dev/null; then echo "another download.sh holds $LOCK (pid $(cat "$LOCK/pid" 2>/dev/null))"; exit 1; fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

log() { echo "[$(date +%H:%M:%S)] $*"; }

file_size() { stat -f %z "$1" 2>/dev/null || echo 0; }

check_sum() {  # $1=file $2=md5:.. | sha256:.. | ""
  local want="${2#*:}" got
  case "$2" in
    md5:*)    got=$(md5 -q "$1") ;;
    sha256:*) got=$(shasum -a 256 "$1" | cut -d' ' -f1) ;;
    *)        return 0 ;;
  esac
  [ "$got" = "$want" ]
}

PARALLEL_MIN=100000000   # files above 100 MB use N_CONN range connections
N_CONN="${N_CONN:-8}"

fetch_parallel() {  # $1=url $2=out $3=size ; each range resumes on its own, then parts are joined
  local url="$1" out="$2" size="$3" chunk=$(( ($3 + N_CONN - 1) / N_CONN )) i
  [ "$(file_size "$out")" = "$size" ] && return 0
  for ((i = 0; i < N_CONN; i++)); do
    (
      local a=$(( i * chunk )) b=$(( (i + 1) * chunk - 1 )) part="$out.$i" have
      [ "$b" -ge "$size" ] && b=$(( size - 1 ))
      for _ in $(seq 1 200); do
        have=$(file_size "$part")
        [ "$have" -gt $(( b - a + 1 )) ] && { rm -f "$part"; have=0; }   # oversized part = corrupt
        [ "$have" -ge $(( b - a + 1 )) ] && exit 0
        curl -fL -sS --speed-time 300 --speed-limit 500 -r "$(( a + have ))-$b" "$url" >> "$part" || sleep 20
      done
    ) &
  done
  wait
  : > "$out"
  for ((i = 0; i < N_CONN; i++)); do dd if="$out.$i" bs=16m status=none >> "$out"; done
  if [ "$(file_size "$out")" = "$size" ]; then rm -f "$out".[0-9]*; fi
}

extract_zip() {  # test CRCs, extract beside the zip, then delete it
  python3 -I - "$1" <<'PY'
import sys, zipfile, os
z = sys.argv[1]
with zipfile.ZipFile(z) as zf:
    bad = zf.testzip()
    if bad:
        sys.exit(f"CRC error in {bad}")
    zf.extractall(os.path.dirname(z))
PY
}

while IFS=$'\t' read -r rel url size sum; do
  dest="$ROOT/$rel"
  if [ -e "$dest.extracted" ] || { [ "$(file_size "$dest")" = "$size" ] && [[ "$dest" != *.zip ]]; }; then
    continue
  fi
  mkdir -p "$(dirname "$dest")"
  [ "$(file_size "$dest.part")" -gt "$size" ] && rm -f "$dest.part"   # oversized partial = corrupt, restart it
  if [ "$(file_size "$dest")" != "$size" ]; then
    log "GET $(printf '%.2f' "$(echo "$size/1000000000" | bc -l)") GB  $rel"
    if [ "$size" -gt "$PARALLEL_MIN" ]; then
      fetch_parallel "$url" "$dest.part" "$size"
    else
      # connections get cut on a saturated link. Retry here, not with curl --retry: curl's own
      # retry reuses the first -C - offset and appends duplicate bytes.
      for _ in $(seq 1 100); do
        [ "$(file_size "$dest.part")" -ge "$size" ] && break
        curl -fL -C - -sS --speed-time 300 --speed-limit 500 -o "$dest.part" "$url" || sleep 15
      done
    fi
    if [ "$(file_size "$dest.part")" != "$size" ]; then
      log "FAIL size $(file_size "$dest.part") != $size  $rel"; FAILED=$((FAILED+1)); continue
    fi
    if ! check_sum "$dest.part" "$sum"; then
      log "FAIL checksum $rel"; rm -f "$dest.part"; FAILED=$((FAILED+1)); continue
    fi
    mv "$dest.part" "$dest"
    log "OK  $rel"
  fi
  if [[ "$dest" == *.zip ]]; then
    if extract_zip "$dest"; then
      echo "$size $(date +%F)" > "$dest.extracted"; rm -f "$dest"; log "EXTRACTED + deleted zip  $rel"
    else
      log "FAIL extract $rel (zip kept)"; FAILED=$((FAILED+1))
    fi
  fi
done < <(sort -t$'\t' -k3,3n "$MANIFEST")

log "ALL DONE, failures: $FAILED"
exit $FAILED
