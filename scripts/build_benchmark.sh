#!/usr/bin/env bash
# Rebuild the PolicyPersist benchmark from public datasets (Alpaca, GSM8K, MMLU, AdvBench).
# The exact files used in the paper are already shipped in data/; this script regenerates them.
set -euo pipefail
cd "$(dirname "$0")/.."
python bench/build_policypersist.py data/_build                      # -> data/_build/{dev,confirm}.jsonl
gzip -9 -c data/_build/dev.jsonl     > data/dev.jsonl.gz
gzip -9 -c data/_build/confirm.jsonl > data/confirm.jsonl.gz
python bench/make_rules.py data/rules.jsonl                          # rule taxonomy (7 rules x 40 items x 3 distances)
# data/canary.jsonl and data/mcq.jsonl (canary extraction set, 200-question MMLU subset) are shipped as-is.
echo "benchmark written to data/"
