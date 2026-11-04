#!/bin/sh
# Assembles the homepage in _site/, copying the paper media so git holds one copy of each.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/_site"
preprint="$root/paper/r18_preprint_20261104_v1"

rm -rf "$out"
mkdir -p "$out/media/figures"
cp -R "$root/site/." "$out/"
rm "$out/build.sh"
cp "$root"/paper/video/*.mp4 "$root"/paper/video/poster*.jpg "$out/media/"
cp "$preprint/manuscript.pdf" "$out/media/"
cp "$preprint"/figures/budget_sweep.png "$preprint"/figures/same_panel.png \
  "$preprint"/figures/limit_parity.png "$preprint"/figures/real_forecast_evidence.png \
  "$out/media/figures/"
touch "$out/.nojekyll"
echo "Built $out"
