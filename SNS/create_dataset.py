import json
import numpy as np
import os
import torch

JSON_FILE = "./Pareto_100/Matched_Target_Tokens.json"
NPY_FILE = "Extracted_Optimization_Data/optimization_hs.npy"
META_FILE = "Extracted_Optimization_Data/optimization_metadata.json"
OUTPUT_PT = "./Pareto_100/HardNegativeSamples_Pareto100.pt"

def extract_to_pt():
    if not os.path.exists(JSON_FILE) or not os.path.exists(NPY_FILE):
        print(f"Input file not found. Check paths:\nJSON: {JSON_FILE}\nNPY: {NPY_FILE}")
        return

    with open(JSON_FILE, "r", encoding="utf-8") as f:
        matched_data = json.load(f)

    hs_matrix = np.load(NPY_FILE, mmap_mode='r')

    x_list = []
    y_list = []

    print(f"Processing {len(matched_data)} entries.")

    for i, item in enumerate(matched_data):
        hs_idx = item.get("HiddenstateIndex")

        if hs_idx == "N/A" or hs_idx is None:
            continue

        try:
            vector = hs_matrix[hs_idx, 0].copy()
            x_list.append(vector)

            y_list.append(0)

            if i % 2000 == 0:
                print(f"Extracted {i} entries...")
        except IndexError:
            print(f"Skipping out-of-range index: {hs_idx}")
            continue

    if not x_list:
        print("No valid samples extracted; check HiddenstateIndex.")
        return

    print("Converting to PyTorch tensors...")
    x_tensor = torch.from_numpy(np.array(x_list)).float()
    y_tensor = torch.tensor(y_list, dtype=torch.long)

    data_to_save = {
        "x": x_tensor,
        "y": y_tensor,
        "metadata": "Extracted from optimization_hs at time step 1 (index 1)"
    }

    torch.save(data_to_save, OUTPUT_PT)

    print("Done.")
    print(f"Saved to: {OUTPUT_PT}")
    print(f"X shape: {x_tensor.shape} (features)")
    print(f"Y shape: {y_tensor.shape} (labels)")

if __name__ == "__main__":
    extract_to_pt()


# sample_meta = all_metadata[0]
# meta_q = sample_meta["question_index"]

# sample_cot = cot_data[0]
# cot_q = sample_cot["question_index"]

# meta_keys = {(int(m["question_index"]), int(m["step"])) for m in all_metadata}
# cot_keys = {(int(c["question_index"]), i) for c in cot_data for i, _ in enumerate(c.get("cot_token_ids", []))}

# intersection = meta_keys.intersection(cot_keys)

# if len(intersection) == 0:
