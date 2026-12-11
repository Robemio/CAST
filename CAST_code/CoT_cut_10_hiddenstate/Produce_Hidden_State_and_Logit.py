import torch
import json
import os
import numpy as np
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

MODEL_PATH = os.environ.get("CAST_MODEL_PATH", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
SOURCE_STATS_PATH = "Dataset_Information/all_truncation_stats.json"
ORIG_DATA_PATH = "../produce_with_entropy_and_rank/outputs/cot_entropy_and_rank.json"

SAVE_DIR = "Extracted_Full_Truncation_Data"
TARGET_LAYER = -1
WINDOW_SIZE = 2
SAVE_INTERVAL = 100
#DEVICE = "auto"
DEVICE = "cuda:0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0"
    #device_map="auto"
).eval()

think_end_id = tokenizer.convert_tokens_to_ids("</think>")
os.makedirs(SAVE_DIR, exist_ok=True)

meta_path = os.path.join(SAVE_DIR, "truncation_metadata.json")
hs_path = os.path.join(SAVE_DIR, "truncation_hs.npy")
logits_path = os.path.join(SAVE_DIR, "truncation_logits.json")

print("Loading truncation statistics...")
with open(SOURCE_STATS_PATH, "r", encoding="utf-8") as f:
    stats_list = json.load(f)
    from collections import defaultdict
    grouped_stats = defaultdict(list)
    for s in stats_list:
        grouped_stats[s["question_index"]].append(s)

print("Loading original reasoning trajectories...")
with open(ORIG_DATA_PATH, "r", encoding="utf-8") as f:
    orig_list = json.load(f)
    orig_lookup = {item["question_index"]: item for item in orig_list}

all_hidden_states = []
metadata = []
point_logits = {}
processed_q_indices = set()

if os.path.exists(meta_path) and os.path.exists(hs_path):
    print("Existing progress found, restoring...")
    metadata = json.load(open(meta_path, "r", encoding="utf-8"))
    all_hidden_states = list(np.load(hs_path))
    if os.path.exists(logits_path):
        point_logits = json.load(open(logits_path, "r", encoding="utf-8"))
    processed_q_indices = {m["question_index"] for m in metadata}
    print(f"Restored {len(processed_q_indices)} questions.")

pending_q_indices = [idx for idx in grouped_stats.keys() if idx not in processed_q_indices]

def save_progress(hs_list, meta_list, logits_dict):
    arr_to_save = np.array(hs_list)
    np.save(hs_path, arr_to_save)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_list, f, indent=2, ensure_ascii=False)

    with open(logits_path, "w", encoding="utf-8") as f:
        json.dump(logits_dict, f, indent=2, ensure_ascii=False)

    del arr_to_save
    gc.collect()

hs_counter = len(all_hidden_states)

for i, q_idx in enumerate(tqdm(pending_q_indices, desc="Extracting full features")):
    if q_idx not in orig_lookup: continue

    orig_item = orig_lookup[q_idx]
    cot_ids = orig_item["cot_token_ids"]
    ori_ranks = orig_item["endofthink_rank"]

    prompt = f"Please solve this math problem.\nPlease reason step by step.\nPut your final answer within \\boxed{{}}.\nQuestion: {orig_item['question']}\n<think>\n"
    input_ids_prompt = tokenizer(prompt, return_tensors="pt").input_ids[0]
    full_input_ids = torch.cat([input_ids_prompt, torch.tensor(cot_ids)], dim=-1).unsqueeze(0).to(DEVICE)
    offset = len(input_ids_prompt)

    with torch.no_grad():
        outputs = model(full_input_ids, output_hidden_states=True)

    hs_layer = outputs.hidden_states[TARGET_LAYER].float().cpu()
    logits_all = outputs.logits.float().cpu()

    for test_info in grouped_stats[q_idx]:
        step_idx = test_info["cut_at_step"]
        abs_pos = offset + step_idx - 1

        if abs_pos < (WINDOW_SIZE - 1) or abs_pos >= full_input_ids.shape[-1] - 1:
            continue

        seq_hs = hs_layer[0, (abs_pos - WINDOW_SIZE + 2) : (abs_pos + 2), :].numpy()
        all_hidden_states.append(seq_hs)

        current_logits = logits_all[0, abs_pos, :]
        think_logit = current_logits[think_end_id].item()
        recalc_rank = (current_logits > think_logit).sum().item()

        ori_rank_at_step = ori_ranks[step_idx] if step_idx < len(ori_ranks) else -1

        point_key = f"{q_idx}_{step_idx}"
        point_logits[point_key] = {
            "question_index": q_idx,
            "step": step_idx,
            "think_end_logit": float(think_logit),
            "original_rank": int(ori_rank_at_step),
            "recalculated_rank": int(recalc_rank),
            "max_logit": float(torch.max(current_logits).item()),
            "pass_rate": test_info["pass_rate"]
        }

        metadata.append({
            "question_index": q_idx,
            "step": int(step_idx),
            "pass_rate": test_info["pass_rate"],
            "original_rank": int(ori_rank_at_step),
            "recalculated_rank": int(recalc_rank),
            "hidden_state_index": hs_counter,
            "avg_content_token_len": test_info["avg_content_token_len"]
        })
        hs_counter += 1

    if (i + 1) % SAVE_INTERVAL == 0:
        save_progress(all_hidden_states, metadata, point_logits)

    del outputs, hs_layer, logits_all
    torch.cuda.empty_cache()

save_progress(all_hidden_states, metadata, point_logits)
print(f"Done. Total feature vectors: {len(all_hidden_states)}")
