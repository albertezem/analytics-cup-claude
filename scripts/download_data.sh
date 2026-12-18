#!/usr/bin/env bash
# Download SkillCorner A-League 2024/25 open data (match metadata + 10 fps tracking).
# Tracking files are Git LFS objects, so they are fetched from GitHub's media host.
set -euo pipefail
DEST=${1:-data/raw}
mkdir -p "$DEST"
TMP=$(mktemp -d)
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/SkillCorner/opendata "$TMP/opendata"
for d in "$TMP"/opendata/data/matches/*/; do
  id=$(basename "$d")
  mkdir -p "$DEST/$id"
  cp "$d"/*.json "$d"/*.csv "$DEST/$id/"
  f="$DEST/$id/${id}_tracking_extrapolated.jsonl"
  [ -s "$f" ] && [ "$(head -c 7 "$f")" != "version" ] && continue
  curl -sSL --retry 4 -o "$f" \
    "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/$id/${id}_tracking_extrapolated.jsonl"
done
rm -rf "$TMP"
echo "done: $(ls "$DEST" | wc -l) matches in $DEST"
