#!/bin/sh
# Assembles the homepage in _site/, copying preprint and video media so git holds one copy of each.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/_site"
preprint="$root/paper/preprint"

rm -rf "$out"
mkdir -p "$out/media/figures"
cp -R "$root/site/." "$out/"
rm "$out/build.sh"
cp "$preprint/manuscript.pdf" "$out/media/"
cp "$preprint"/figures/budget_sweep.png \
  "$preprint"/figures/method_and_decision.png \
  "$preprint"/figures/clustered_missing_mass_and_pareto.png \
  "$preprint"/figures/ml_ecosystem_pyod_and_neural_sbi.png \
  "$preprint"/figures/benchmark_cancellation.png \
  "$preprint"/figures/limit_parity.png \
  "$preprint"/figures/real_forecast_evidence.png \
  "$out/media/figures/"
if [ -d "$root/paper/video" ]; then
  cp "$root"/paper/video/*.mp4 \
    "$root"/paper/video/poster*.jpg \
    "$root"/paper/video/*.srt \
    "$out/media/"
fi
touch "$out/.nojekyll"
echo "Built $out"
