import json
import os
from collections import Counter

PERFECT_JSON = "../produce_with_entropy_and_rank/outputs/endofthink_rank_regen_perfect.json"
SOURCE_JSON = "../produce_with_entropy_and_rank/outputs/cot_entropy_and_rank.json"
FULL_STATS_FILE = "Full_Token_Counts.json"
HIGH_FREQ_FILE = "./Pareto_100/Target_Token_Id_pct.json"

def main():
    perfect_indices = {}

    if not os.path.exists(PERFECT_JSON):
        print(f"Error: reference file not found: {PERFECT_JSON}")
        return

    print(f"Reading reference: {PERFECT_JSON}...")
    with open(PERFECT_JSON, "r", encoding="utf-8") as f:
        perfect_data = json.load(f)

    for item in perfect_data:
        q_idx = item.get("question_index")
        for test in item.get("truncation_tests", []):
            if test.get("pass_at_4_rate") == 1.0 and test.get("rank_of_think") != 0:
                if q_idx not in perfect_indices:
                    perfect_indices[q_idx] = []
                perfect_indices[q_idx].append(test.get("cut_at_step"))

    if not os.path.exists(SOURCE_JSON):
        print(f"Error: source data not found: {SOURCE_JSON}")
        return

    print("Mapping cut points to token IDs...")
    with open(SOURCE_JSON, "r", encoding="utf-8") as f:
        source_data = json.load(f)

    target_tokens = []
    source_dict = {item["question_index"]: item for item in source_data}

    for q_idx, cut_steps in perfect_indices.items():
        if q_idx in source_dict:
            token_ids = source_dict[q_idx].get("cot_token_ids", [])
            for step in cut_steps:
                if step < len(token_ids):
                    target_tokens.append(token_ids[step])

    if not target_tokens:
        print("No matching points after filtering.")
        return

    token_counts = Counter(target_tokens)
    sorted_items = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)

    total_sum = sum(token_counts.values())
    percentage = 1.00
    target_threshold = total_sum * percentage

    cumulative_sum = 0
    high_freq_results = {}

    print(f"\nToken frequency report (cumulative threshold {percentage*100}%):")
    print(f"{'-'*55}")
    print(f"{'Rank':<6} | {'Token ID':<10} | {'Count':<8} | {'Cum. %':<9}")
    print(f"{'-'*55}")

    for i, (tid, count) in enumerate(sorted_items, 1):
        cumulative_sum += count
        cum_ratio = (cumulative_sum / total_sum) * 100

        high_freq_results[tid] = count

        if i <= 15:
            print(f"{i:<8} | {tid:<10} | {count:<8} | {cum_ratio:>7.2f}%")
        elif i == 16 and cumulative_sum < target_threshold:
            print("... (omitted) ...")

        if cumulative_sum >= target_threshold:
            if i > 15:
                print(f"{i:<8} | {tid:<10} | {count:<8} | {cum_ratio:>7.2f}%")
            print(f"{'-'*55}")
            print(f"Cumulative share reached {cum_ratio:.2f}% (target {percentage*100}%)")
            print(f"Key tokens: {i} / {len(token_counts)}")
            break

    full_stats_sorted = {tid: count for tid, count in sorted_items}

    with open(FULL_STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(full_stats_sorted, f, indent=2)

    with open(HIGH_FREQ_FILE, "w", encoding="utf-8") as f:
        json.dump(high_freq_results, f, indent=2)

    print("\nSaved in descending order:")
    print(f"   - full frequency table: {FULL_STATS_FILE}")
    print(f"   - {percentage*100}% cumulative table: {HIGH_FREQ_FILE}")

if __name__ == "__main__":
    main()
