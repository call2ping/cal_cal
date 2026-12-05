#!/usr/bin/env bash
# Downloads THFOOD-50 (all) and part of Food-101 (parquet) from Hugging Face, in parallel, resumable.
cd "$(dirname "$0")/data"
H=https://huggingface.co/datasets
get() { curl -sfL -C - --retry 5 -o "$1" "$2" && echo "done $1" || echo "FAIL $1"; }
for f in train-00000-of-00004-23c16aa1ab00b30b train-00001-of-00004-d08e1d1df1c70fcd train-00002-of-00004-913bb8650d018827 train-00003-of-00004-85a05982403a4770 val-00000-of-00001-53e00a412e320f47 test-00000-of-00001-6d373025c86f0bd2; do
  get thfood/$f.parquet "$H/thean/THFOOD-50/resolve/main/data/$f.parquet" &
done
for f in train-00000-of-00008 train-00001-of-00008 train-00002-of-00008 validation-00000-of-00003; do
  get food101/$f.parquet "$H/ethz/food101/resolve/main/data/$f.parquet" &
done
wait
