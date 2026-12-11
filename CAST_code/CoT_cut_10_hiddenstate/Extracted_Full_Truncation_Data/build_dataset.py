import numpy as np
import torch
from torch.utils.data import TensorDataset
import json
import os
from collections import defaultdict

SOURCE_METADATA = "truncation_metadata.json"
SAVE_PATH_FILTERED = "filtered_truncation_metadata.json"

def filter_metadata():
    if not os.path.exists(SOURCE_METADATA):
        print(f"Source file not found: {SOURCE_METADATA}")
        return

    print(f"Loading data: {SOURCE_METADATA}")
    with open(SOURCE_METADATA, "r", encoding="utf-8") as f:
        data = json.load(f)

    group_by_q = defaultdict(list)
    for entry in data:
        group_by_q[entry["question_index"]].append(entry)

    final_filtered_data = []
    removed_q_count = 0
    removed_point_count = 0

    for q_idx, entries in group_by_q.items():
        all_pass_rates = [float(e.get("pass_rate", 0.0)) for e in entries]

        if not all_pass_rates or max(all_pass_rates) == 0:
            removed_q_count += 1
            continue

        for entry in entries:
            orig_r = entry.get("original_rank", -1)
            recalc_r = entry.get("recalculated_rank", -1)

            if orig_r == 0 and recalc_r == 0:
                removed_point_count += 1
                continue

            final_filtered_data.append(entry)

    final_filtered_data.sort(key=lambda x: (x["question_index"], x["step"]))

    with open(SAVE_PATH_FILTERED, "w", encoding="utf-8") as f:
        json.dump(final_filtered_data, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Dropped questions whose pass rate is all zero: {removed_q_count}")
    print(f"Dropped points with zero original and recalculated rank: {removed_point_count}")
    print(f"Retained entries: {len(final_filtered_data)}")
    print(f"Saved to: {SAVE_PATH_FILTERED}")

SOURCE_FILE = "truncation_logits.json"
SAVE_PATH = "filtered_truncation_logits.json"

def filter_logits():
    if not os.path.exists(SOURCE_FILE):
        print(f"Source file not found: {SOURCE_FILE}")
        return

    print(f"Loading dict-format data: {SOURCE_FILE}")
    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    q_groups = defaultdict(list)
    for key, value in data.items():
        q_groups[value["question_index"]].append(key)

    filtered_data = {}
    removed_q_count = 0
    removed_point_count = 0

    for q_idx, keys in q_groups.items():
        all_pass_rates = [data[k].get("pass_rate", 0.0) for k in keys]

        if not all_pass_rates or max(all_pass_rates) == 0:
            removed_q_count += 1
            continue

        for k in keys:
            item = data[k]
            orig_r = item.get("original_rank", -1)
            recalc_r = item.get("recalculated_rank", -1)

            if orig_r == 0 and recalc_r == 0:
                removed_point_count += 1
                continue

            filtered_data[k] = item

    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(filtered_data, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Dropped questions whose pass rate is all zero: {removed_q_count}")
    print(f"Dropped points with zero original and recalculated rank: {removed_point_count}")
    print(f"Total points before filtering: {len(data)}")
    print(f"Points after filtering: {len(filtered_data)}")
    print(f"Saved to: {SAVE_PATH}")


def build_dataset():

    print("Loading data...")

    with open("filtered_truncation_metadata.json", "r", encoding="utf-8") as f:
        metadata_list = json.load(f)

    with open("filtered_truncation_logits.json", "r", encoding="utf-8") as f:
        logits_dict = json.load(f)

    hs_features = np.load("truncation_hs.npy")

    print("Extracting hidden states at time step 1 and building regression labels...")

    X_list = []
    Y_list = []
    missing_keys = []

    for meta in metadata_list:
        q_idx = meta["question_index"]
        step = meta["step"]
        key = f"{q_idx}_{step}"
        hs_idx = meta["hidden_state_index"]

        if key in logits_dict:
            data = logits_dict[key]

            if data.get("pass_rate") == 1.0:
                y_val = data["max_logit"] - data["think_end_logit"] + 5
            else:
                y_val = 0

            x_val = hs_features[hs_idx, 1, :]

            X_list.append(x_val)
            Y_list.append(y_val)
        else:
            missing_keys.append(key)

    X_np = np.array(X_list, dtype=np.float32)
    Y_np = np.array(Y_list, dtype=np.float32)

    print("Data extraction done.")
    print(f"Aligned samples: {len(X_np)}")
    if missing_keys:
        print(f"Missing keys: {len(missing_keys)}")

    X_tensor = torch.from_numpy(X_np)
    Y_tensor = torch.from_numpy(Y_np)

    dataset = TensorDataset(X_tensor, Y_tensor)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_filename = "processed_dataset_truncations_enhancement_hs_softlabel_pos+5neg=0.pt"

    save_path = os.path.join(script_dir, save_filename)

    torch.save(dataset, save_path)

    print(f"Dataset saved to: {save_path}")

if __name__ == "__main__":
    filter_metadata()
    filter_logits()
    build_dataset()
