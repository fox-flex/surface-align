#!/usr/bin/env bash
# Downloads the public datasets used by surface-align into ./data (about 4.3 GB).
# Safe to re-run: finished parts are skipped, partial downloads resume.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/tum data/tless data/tless_v2 && cd data

get() { [ -f "$2" ] || curl -fL --retry 3 -C - -o "$2.part" "$1" && { [ -f "$2" ] || mv "$2.part" "$2"; }; }

# TUM RGB-D (CC BY 4.0): Kinect v1, 30 Hz, motion-capture ground truth.
for s in freiburg1_xyz freiburg1_rpy freiburg2_xyz; do
  [ -n "${SKIP_TUM:-}" ] && break
  fr=${s%%_*}
  if [ ! -d "tum/rgbd_dataset_$s" ]; then
    get "https://cvg.cit.tum.de/rgbd/dataset/$fr/rgbd_dataset_$s.tgz" "tum/$s.tgz"
    tar -xzf "tum/$s.tgz" -C tum && rm "tum/$s.tgz"
  fi
done

# T-LESS, BOP format (CC BY 4.0): CAD models + BOP'19 test views (Primesense).
HF=https://huggingface.co/datasets/bop-benchmark/tless/resolve/main
for z in tless_base tless_models tless_test_primesense_bop19; do
  if [ ! -f "tless/.$z" ]; then
    get "$HF/$z.zip" "tless/$z.zip"
    unzip -qo "tless/$z.zip" -d tless && rm "tless/$z.zip" && touch "tless/.$z"
  fi
done

# T-LESS v2 original release: scene 01 from both sensors (structured light vs time-of-flight).
TL=http://ptak.felk.cvut.cz/darwin/t-less/v2
for sensor in primesense kinect; do
  z=t-less_v2_test_${sensor}_01
  if [ ! -f "tless_v2/.$z" ]; then
    get "$TL/$z.zip" "tless_v2/$z.zip"
    rm -rf tless_v2/tmp && unzip -qo "tless_v2/$z.zip" -d tless_v2/tmp
    rm -rf "tless_v2/${sensor}_01" && mv tless_v2/tmp/01 "tless_v2/${sensor}_01"
    rm -rf tless_v2/tmp "tless_v2/$z.zip" && touch "tless_v2/.$z"
  fi
done

# SpyGRT sample recordings (MIT): two RealSense D415 cameras, calibration board + object.
[ -d spygrt ] || git clone -q --depth 1 https://github.com/Image-X-Institute/SpyGRT.git spygrt

echo "done"; du -sh ./* 2>/dev/null
