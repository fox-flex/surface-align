#!/usr/bin/env bash
# Build, test, prepare data, run every experiment and regenerate results/report.md.
# Needs: scripts/download_data.sh done, .venv with tools' Python packages (see README).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p results/raw/{synthetic,realtime,tum,tless,sensor}

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j > /dev/null
./build/tests

[ -f data/synthetic/occlusion/gt.txt ] || $PY tools/make_synthetic.py
$PY tools/prepare_data.py tum tless tless_v2 spygrt

for s in data/synthetic/*/; do ./build/align "$s" --out "results/raw/synthetic/$(basename "$s").csv"; done
./build/align data/synthetic/breathing --realtime --out results/raw/realtime/breathing.csv
$PY tools/coarse_phantom.py > /dev/null

for s in data/seq/tum_*/; do n=$(basename "$s"); ./build/align "$s" --out "results/raw/tum/${n#tum_}.csv"; done

for s in data/tless/test_primesense/*/; do
  n=$(basename "$s")
  ./build/tless_eval "$s" data/tless/model_points --out "results/raw/tless/refine_$n.csv" --mags 0:0,2:1,5:3,10:5,20:10,40:20 --trials 2
  ./build/tless_eval "$s" data/tless/model_points --out "results/raw/tless/coarse_$n.csv" --coarse 80:180 --trials 1 --max-images 10
done
for k in primesense kinect; do
  ./build/tless_eval "data/tless_v2/bop/${k}_01" data/tless/model_points --out "results/raw/sensor/${k}_01.csv" --mags 0:0,10:5 --trials 2
done

$PY tools/spygrt_eval.py > /dev/null
$PY tools/baselines.py > /dev/null
$PY tools/render_gif.py
$PY tools/evaluate.py
