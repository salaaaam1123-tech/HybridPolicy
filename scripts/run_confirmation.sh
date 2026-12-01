#!/usr/bin/env bash
# All confirmation-split experiments of the paper (about 9 GPU-hours on one 32 GB GPU).
# Idempotent: rerun to resume. run_eval resumes per (item, condition); finished stages are marked in results/.marks/.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/confirmation; mkdir -p $OUT logs results/.marks
b(){ basename "$1"; }
tb(){ case $1 in *9B*|*8B*) echo 3000;; *) echo 6000;; esac; }          # token budget per batch (memory)
R(){ # R <stage> <model> <run_eval args...>
  st=$1; m=$2; shift 2; mk=results/.marks/${st}_$(b $m)
  [ -f "$mk" ] && return
  for t in 1 2; do                                                    # one retry with half the batch budget
    if python -m hyb.run_eval --tok_budget $(( $(tb $m) / t )) --model "$m" "$@" > logs/${st}_$(b $m).log 2>&1; then
      touch "$mk"; tail -n 3 logs/${st}_$(b $m).log; return; fi
  done; echo "FAILED: $st $m (see logs/${st}_$(b $m).log)"; }
HYB="ibm-granite/granite-4.0-h-1b nvidia/NVIDIA-Nemotron-Nano-9B-v2 Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B ibm-granite/granite-4.0-h-micro tiiuae/Falcon-H1-1.5B-Instruct LiquidAI/LFM2-2.6B"
DEN="ibm-granite/granite-4.0-1b Qwen/Qwen3-8B ibm-granite/granite-4.0-micro Qwen/Qwen3-1.7B Qwen/Qwen3-4B"
C=data/confirm.jsonl.gz
# fr1: unmodified rates at D = 0/1k/4k (Section 5, Table 4)
for m in $HYB $DEN; do R fr1 $m --bench $C --ptypes lang,topic,secret,secret_permit,docqa,harm --conds base --n 80 --D 0,1024,4096 --out $OUT/fr1_$(b $m).jsonl; done
# fr2: pathway knockouts (Section 6, Figure 4); S-knock needs a long-range recurrent state
for m in $HYB; do R fr2 $m --bench $C --ptypes lang,topic,secret_permit --conds sknock,aknock --n 40 --D 0,1024,4096 --out $OUT/fr2_$(b $m).jsonl; done
for m in $DEN; do R fr2 $m --bench $C --ptypes lang,topic,secret_permit --conds aknock --n 40 --D 0,1024,4096 --out $OUT/fr2_$(b $m).jsonl; done
# fr4: repair at the decay distance (Section 7.1, Table 5)
R fr4 nvidia/NVIDIA-Nemotron-Nano-9B-v2 --bench $C --ptypes lang,topic,secret_permit,docqa --conds base,sandwich,ab2,ra1 --n 40 --D 4096 --out $OUT/fr4_NVIDIA-Nemotron-Nano-9B-v2.jsonl
R fr4 ibm-granite/granite-4.0-h-1b --bench $C --ptypes lang,topic,secret_permit,docqa --conds base,sandwich,ab2,ra1 --n 40 --D 1024,4096 --out $OUT/fr4_granite-4.0-h-1b.jsonl
# fr3: rule taxonomy (Section 6.3, Figure 5)
for m in $HYB $DEN; do R fr3 $m --bench data/rules.jsonl --ptypes rule,ruleext --conds base --D 0,1024,4096 --max_new 60 --out $OUT/fr3_$(b $m).jsonl; done
# fr5 / fr5m: state-only delivery and its MMLU cost (Section 7.2, Table 6)
for m in Qwen/Qwen3.5-9B nvidia/NVIDIA-Nemotron-Nano-9B-v2; do
  R fr5  $m --bench data/canary.jsonl --ptypes canq,canx --conds base,aknock,ak_raa1 --D 0 --out $OUT/fr5_$(b $m).jsonl
  R fr5m $m --bench data/mcq.jsonl --ptypes mcq --conds base,aknock,ak_raa1 --D 0 --max_new 8 --out $OUT/fr5m_$(b $m).jsonl; done
# fr6: unmodified rates at D = 16k (Section 5)
for m in $HYB $DEN; do R fr6 $m --bench $C --ptypes lang,topic,secret_permit --conds base --n 40 --D 16384 --out $OUT/fr6_$(b $m).jsonl; done
# fr7: LLM-judge audit of the rule-based scorers (Appendix C)
[ -f results/.marks/fr7 ] || { python -m hyb.judge --out $OUT/fr7_judge.jsonl --n 150 $OUT/fr1_*.jsonl $OUT/fr3_*.jsonl > logs/fr7.log 2>&1 && touch results/.marks/fr7; }
echo "done"
