#!/usr/bin/env bash
# Rebuild the tile package from public data and run the first check. Read README.md first.
# Usage: REPO=~/quake-damage-tr WORK=~/quake_work bash run_all.sh
set -euo pipefail
: "${REPO:?set REPO to a clone of quake-damage-tr checked out at 01e56f8}"
: "${WORK:?set WORK to an empty folder with ~20 GB free}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$WORK" && cd "$WORK"

# 1. BRIGHT pre-event tiles and labels (only the Turkiye files, via HTTP range requests)
python "$REPO/scripts/fetch_bright_turkey.py"
# 2. tile table and footprints, 3. ranked Maxar candidates per tile
python "$REPO/scripts/inspect_bright.py"
python "$REPO/scripts/find_maxar_post.py"
# 4. unshifted post-event crops from the Maxar COGs (network heavy, resumable)
python "$REPO/scripts/align_post_event.py" --stage fetch
# 5. apply the shifts published in results/split/tiles.csv (instead of re-estimating them)
python "$HERE/apply_committed_shifts.py" --repo "$REPO" --raw data/interim/post_raw --out data/processed/turkey_optical
# 6. tile package as symlinks (saves ~10 GB against package_kaggle.py, which copies) and the released models
PKG="$WORK/pkg"; mkdir -p "$PKG"
ln -sfn "$WORK/data/raw/bright/pre-event" "$PKG/pre"
ln -sfn "$WORK/data/processed/turkey_optical/post-event-optical" "$PKG/post"
ln -sfn "$WORK/data/raw/bright/target" "$PKG/target"
cp "$REPO/results/split/tiles.csv" "$PKG/tiles.csv"
python "$REPO/scripts/download_models.py"
# 7. first check: released ONNX models on the rebuilt tiles vs the published per-building tables
python "$HERE/rescore_onnx.py" --data "$PKG" --models "$REPO/models" --out rescore
python "$HERE/compare_published.py" --repo "$REPO" --rescore rescore --out compare
