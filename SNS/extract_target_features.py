import torch
import json
import os
import numpy as np
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

MODEL_PATH = os.environ.get("CAST_MODEL_PATH", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
SOURCE_JSON_PATH = "Dataset_Information/shortest_path_potential_windows1.json"
ORIG_DATA_PATH = "../produce_with_entropy_and_rank/outputs/cot_entropy_and_rank.json"

SAVE_DIR = "Extracted_Optimization_Data"
TARGET_LAYER = -1
WINDOW_SIZE = 1
SAVE_INTERVAL = 100
device = "cuda:0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map={"":"cuda:0"}
    # device_map="auto"
).eval()

think_end_id = tokenizer.convert_tokens_to_ids("</think>")
os.makedirs(SAVE_DIR, exist_ok=True)

meta_path = os.path.join(SAVE_DIR, "optimization_metadata.json")
hs_path = os.path.join(SAVE_DIR, "optimization_hs.npy")
logits_path = os.path.join(SAVE_DIR, "golden_cut_logits.json")

all_hidden_states = []
metadata = []
golden_logits = {}
processed_q_indices = set()

if os.path.exists(meta_path) and os.path.exists(hs_path):
    print("Restoring extracted data from disk...")
    metadata = json.load(open(meta_path, "r", encoding="utf-8"))

    loaded_hs = np.load(hs_path)
    all_hidden_states = list(loaded_hs)

    if os.path.exists(logits_path):
        golden_logits = json.load(open(logits_path, "r", encoding="utf-8"))

    processed_q_indices = {m["question_index"] for m in metadata}
    print(f"Restored: {len(processed_q_indices)} questions, {len(all_hidden_states)} feature vectors.")

with open(SOURCE_JSON_PATH, "r", encoding="utf-8") as f:
    full_source = json.load(f)
    source_data = [item for item in full_source if item["question_index"] not in processed_q_indices]
    with open(ORIG_DATA_PATH, "r", encoding="utf-8") as f:
        orig_list = json.load(f)
        orig_lookup = {item["question_index"]: item for item in orig_list}

def save_progress(hs_list, meta_list, logits_dict):
    """
    Persist the full in-memory state (loaded plus newly extracted) to disk.
    """
    arr_to_save = np.array(hs_list)
    np.save(hs_path, arr_to_save)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_list, f, indent=2, ensure_ascii=False)

    with open(logits_path, "w", encoding="utf-8") as f:
        json.dump(logits_dict, f, indent=2, ensure_ascii=False)

    del arr_to_save
    gc.collect()

hs_counter = len(all_hidden_states)

for i, item in enumerate(tqdm(source_data, desc="Extracting optimization-path features")):
    q_idx = item["question_index"]
    if q_idx not in orig_lookup: continue

    orig_item = orig_lookup[q_idx]
    cot_ids = orig_item["cot_token_ids"]

    prompt = f"Please solve this math problem.\nPlease reason step by step.\nPut your final answer within \\boxed{{}}.\nQuestion: {orig_item['question']}\n<think>\n"
    input_ids_prompt = tokenizer(prompt, return_tensors="pt").input_ids[0]
    full_input_ids = torch.cat([input_ids_prompt, torch.tensor(cot_ids)], dim=-1).unsqueeze(0).to(model.device)
    offset = len(input_ids_prompt)

    with torch.no_grad():
        outputs = model(full_input_ids, output_hidden_states=True)

        tasks = []
        tasks.append((item["cut_at_step"], "golden_cut", item["cut_at_absolute_rank"]))
        if item.get("potential_early_exit_points"):
            for p in item["potential_early_exit_points"]:
                tasks.append((p["step"], "potential_point", p["absolute_rank"]))

        for step_idx, p_type, r_orig in tasks:
            abs_pos = offset + step_idx - 1
            if abs_pos < (WINDOW_SIZE - 1) or abs_pos >= full_input_ids.shape[-1] - 1:
                continue

            seq_hs_gpu = outputs.hidden_states[TARGET_LAYER][0, (abs_pos - WINDOW_SIZE + 2) : (abs_pos + 2), :]
            all_hidden_states.append(seq_hs_gpu.float().cpu().numpy())

            current_logits_gpu = outputs.logits[0, abs_pos, :]

            think_logit = current_logits_gpu[think_end_id].item()
            max_logit = torch.max(current_logits_gpu).item()
            recalc_rank = (current_logits_gpu > think_logit).sum().item()

            if p_type == "golden_cut":
                golden_logits[str(q_idx)] = {
                    "question_index": q_idx,
                    "think_end_logit": float(think_logit),
                    "original_absolute_rank": int(r_orig),
                    "recalculated_rank": int(recalc_rank),
                    "max_logit": float(max_logit)
                }

            metadata.append({
                "question_index": q_idx,
                "point_type": p_type,
                "step": int(step_idx),
                "original_absolute_rank": int(r_orig),
                "recalculated_rank": int(recalc_rank),
                "hidden_state_index": hs_counter,
                "think_end_logit": float(think_logit),
                "max_logit": float(max_logit)
            })
            hs_counter += 1

    del outputs
    if (i + 1) % 5 == 0:
        torch.cuda.empty_cache()

    if (i + 1) % SAVE_INTERVAL == 0:
        save_progress(all_hidden_states, metadata, golden_logits)

save_progress(all_hidden_states, metadata, golden_logits)
print(f"Done. Total hidden states extracted: {len(all_hidden_states)}")
