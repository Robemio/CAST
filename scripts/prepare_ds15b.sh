#!/usr/bin/env bash
set -euo pipefail
: "${CAST_GSM8K_TRAIN:?Set CAST_GSM8K_TRAIN to the absolute GSM8K train parquet path}"
test -f "$CAST_GSM8K_TRAIN"
cd "$(dirname "$0")/.."
runs=produce_with_entropy_and_rank
trajectory=$runs/outputs
mkdir -p "$trajectory" \
  CoT_cut_10_hiddenstate/Dataset_Information SNS/Dataset_Information \
  SNS/Pareto_100
run() (
    cd "$1"
    "${CAST_PYTHON:-python}" "$2"
)
run "$runs" produce_cot.py
run "$runs" regen_content_answer.py
test -s "$trajectory/endofthink_rank_regen_perfect.json"
run CoT_cut_10_hiddenstate Find_pos.py
run CoT_cut_10_hiddenstate Produce_Hidden_State_and_Logit.py
run CoT_cut_10_hiddenstate/Extracted_Full_Truncation_Data build_dataset.py
run SNS prepare_targets.py
run SNS extract_target_features.py
for script in Find_target_token_id.py Find_hardnegsamples.py create_dataset.py; do
    run SNS "$script"
done
