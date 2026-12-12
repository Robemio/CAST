import json
import os
import numpy as np
from tqdm import tqdm

PERFECT_JSON_PATH =  "../produce_with_entropy_and_rank/outputs/endofthink_rank_regen_perfect.json"
ORIG_RANK_JSON = "../produce_with_entropy_and_rank/outputs/cot_entropy_and_rank.json"

SAVE_PATH = "Dataset_Information/shortest_path_potential_windows1.json"

def main():
    existing_data_dict = {}
    if os.path.exists(SAVE_PATH):
        print(f"Existing progress file found: {SAVE_PATH}, loading...")
        try:
            with open(SAVE_PATH, "r", encoding="utf-8") as f:
                old_data = json.load(f)
                existing_data_dict = {item["question_index"]: item for item in old_data}
            print(f"Loaded {len(existing_data_dict)} existing entries.")
        except Exception as e:
            print(f"Failed to read existing file (possibly malformed): {e}")
    else:
        print("No existing file found, a new one will be created.")

    print(f"Loading truncation evaluation results: {PERFECT_JSON_PATH}")
    with open(PERFECT_JSON_PATH, "r", encoding="utf-8") as f:
        perfect_data = json.load(f)

    print(f"Loading original rank trajectories: {ORIG_RANK_JSON}")
    with open(ORIG_RANK_JSON, "r", encoding="utf-8") as f:
        orig_data = json.load(f)

    orig_lookup = {item["question_index"]: item["endofthink_rank"] for item in orig_data}

    shortest_paths_base = []

    for item in tqdm(perfect_data, desc="Stage 1: golden cut selection"):
        q_idx = item["question_index"]
        truncation_tests = item.get("truncation_tests", [])

        qualified_tests = [t for t in truncation_tests if t.get("pass_at_4_rate", 0) == 1.0]

        if not qualified_tests:
            continue

        test_efficiencies = []
        for t in qualified_tests:
            samples = t.get("samples", [])
            if not samples: continue

            avg_content_len = np.mean([s.get("content_token_len", 0) for s in samples])
            total_len = t["cut_at_step"]

            test_efficiencies.append({
                "test_data": t,
                "total_len": total_len,
                "avg_content_len": avg_content_len
            })

        if not test_efficiencies:
            continue

        best_efficiency = min(test_efficiencies, key=lambda x: x["total_len"])
        best_test = best_efficiency["test_data"]

        shortest_paths_base.append({
            "question_index": q_idx,
            "cut_at_step": int(best_test["cut_at_step"]),
            "cut_at_absolute_rank": int(best_test.get("rank_of_think")),
            "avg_content_token_len": round(float(best_efficiency["avg_content_len"]), 2),
            "total_path_len": round(float(best_efficiency["total_len"]), 2),
            "pass_rate": 1.0
        })

    new_processed_results = {}

    for item in tqdm(shortest_paths_base, desc="Stage 2: potential early-exit points"):
        q_idx = item["question_index"]
        cut_step = item["cut_at_step"]

        if q_idx not in orig_lookup:
            new_processed_results[q_idx] = item
            continue

        full_rank_trace = orig_lookup[q_idx]

        if cut_step <= 0:
            potential_points = None
        else:
            prior_ranks = np.array(full_rank_trace[:cut_step])
            if len(prior_ranks) == 0:
                potential_points = None
            else:
                sorted_indices = np.argsort(prior_ranks)
                top_k_indices = sorted_indices[:]

                potential_points = []
                for idx in top_k_indices:
                    potential_points.append({
                        "step": int(idx),
                        "absolute_rank": int(prior_ranks[idx])
                    })
                potential_points.sort(key=lambda x: x["absolute_rank"])

        new_entry = item.copy()
        new_entry["potential_early_exit_points"] = potential_points
        new_processed_results[q_idx] = new_entry

    existing_data_dict.update(new_processed_results)

    final_to_save = list(existing_data_dict.values())
    final_to_save.sort(key=lambda x: x["question_index"])

    os.makedirs(os.path.dirname(SAVE_PATH) if os.path.dirname(SAVE_PATH) else ".", exist_ok=True)
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(final_to_save, f, indent=2, ensure_ascii=False)

    print(f"\nMerge done. Entries in total: {len(final_to_save)}")
    print(f"Saved to: {SAVE_PATH}")
    print(f"Filtering: {len(perfect_data)} input items, {len(final_to_save)} kept with pass rate 1.0.")


def analyze_shortest_cot(input_file, output_file):
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        final_results = []

        for entry in data:
            q_index = entry.get("question_index")
            truncation_tests = entry.get("truncation_tests", [])

            perfect_passes = [
                test for test in truncation_tests
                if test.get("pass_at_4_rate") == 1.0
            ]

            if perfect_passes:
                shortest_test = min(perfect_passes, key=lambda x: x["cut_at_step"])

                result_node = {
                    "question_index": q_index,
                    "gt": entry.get("gt"),
                    "shortest_cut_at_step": shortest_test["cut_at_step"],
                    "rank_of_think": shortest_test.get("rank_of_think"),
                    "pass_at_4_rate": 1.0
                }
                final_results.append(result_node)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=4, ensure_ascii=False)

        print(f"Analysis done. Processed {len(data)} questions.")
        print(f"{len(final_results)} questions have a truncation point with pass rate 1.0.")
        print(f"Saved to: {output_file}")

    except Exception as e:
        print(f"Error while processing: {e}")


if __name__ == "__main__":
    analyze_shortest_cot(PERFECT_JSON_PATH, "shortest_cot_analysis.json")
    main()
