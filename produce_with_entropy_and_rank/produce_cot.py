import torch
import pandas as pd
import json
import os
import re
import numpy as np
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)
import torch.nn.functional as F
from math_verify import parse, LatexExtractionConfig

# Configuration
TARGET_GPU = "cuda:0"
MODEL_PATH = os.environ.get("CAST_MODEL_PATH", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
DATA_PATH = os.environ["CAST_GSM8K_TRAIN"]
BASE_SAVE_DIR = "outputs"
QUESTION_COUNT = 7473

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map=TARGET_GPU,
    torch_dtype=torch.bfloat16
)

COT_GEN_CONFIG = {
    "max_new_tokens": 12*1024,
    "do_sample": True,
    "temperature": 0.6,
    "top_p": 0.95,
}

# Metrics Recorder
class MetricsRecorder(LogitsProcessor):
    def __init__(self, target_token_id):
        self.rank_buffer = []
        self.target_token_id = target_token_id

    def __call__(self, input_ids, scores):
        target_scores = scores[:, self.target_token_id].unsqueeze(-1)
        ranks = (scores > target_scores).sum(dim=-1)
        self.rank_buffer.append(ranks)

        return scores

def normalize_numeric_string(val_str):
    if val_str is None:
        return None
    try:
        clean_val = re.sub(r"[^0-9.\-+]", "", str(val_str))
        if not clean_val:
            return str(val_str)
        num = float(clean_val)
        return str(int(num)) if num == int(num) else str(num)
    except:
        return str(val_str)

def is_correct(pred, gold):
    try:
        return float(pred) == float(gold)
    except:
        return str(pred).strip() == str(gold).strip()

def extract_answer(text: str):
    if not text:
        return None

    text = text.replace(",", "")

    if "\\boxed" in text:
        match = re.search(r"\\boxed\{(.*?)\}", text)
        raw_answer = match.group(1) if match else text.strip()
    else:
        raw_answer = text.strip()

    try:
        parsed = parse(raw_answer, extraction_mode="first_match",
                       extraction_config=[LatexExtractionConfig(boxed=True, equations=True, units=True)])
        if parsed:
            return normalize_numeric_string(str(parsed[0]))
    except:
        pass

    numbers = re.findall(r"[-+]?\d*\.?\d+", raw_answer)
    if numbers:
        return normalize_numeric_string(numbers[0])

    return None

def extract_from_content(content_text: str):
    """Extract the last \boxed{} value as a number from content_text."""
    if not content_text:
        return None

    boxed_matches = re.findall(r"\\boxed\{(.*?)\}", content_text)

    if boxed_matches:
        last_boxed = boxed_matches[-1].strip()
        numbers = re.findall(r"[-+]?\d*\.?\d+", last_boxed)
        if numbers:
            return normalize_numeric_string(numbers[0])
    return None

def extract_gsm8k_answer(answer_text: str):
    """Extract the final numeric answer from a GSM8K answer field.

    For example "... #### 72" -> "72".
    """
    if not answer_text:
        return None

    match = re.search(r"####\s*([-+]?\d*\.?\d+)", answer_text)
    if match:
        return match.group(1)

    numbers = re.findall(r"[-+]?\d*\.?\d+", answer_text)
    if numbers:
        return numbers[-1]

    return None


def main():
    BATCH_SIZE = 16

    stop_id = tokenizer.convert_tokens_to_ids("</think>")
    if stop_id is None:
        stop_id = tokenizer.eos_token_id

    recorder = MetricsRecorder(target_token_id=stop_id)
    metrics_processor = LogitsProcessorList([recorder])

    df = pd.read_parquet(DATA_PATH)
    df = df[:QUESTION_COUNT]

    os.makedirs(BASE_SAVE_DIR, exist_ok=True)
    save_path = os.path.join(BASE_SAVE_DIR, "cot_entropy_and_rank.json")

    processed_indices = set()
    is_file_empty = True

    if os.path.exists(save_path) and os.path.getsize(save_path) > 5:
        try:
            print("Scanning existing JSON for already processed questions...")
            with open(save_path, "r", encoding="utf-8") as f:
                history_data = json.load(f)
                processed_indices = {item["question_index"] for item in history_data}

            del history_data
            is_file_empty = False
            print(f"Resume state found, skipping {len(processed_indices)} processed questions.")
        except Exception as e:
            print("Failed to parse existing JSON, recovering progress by line scan...")
            is_file_empty = False
            try:
                with open(save_path, "r", encoding="utf-8") as f_repair:
                    for line in f_repair:
                        match = re.search(r'"question_index"\s*:\s*(\d+)', line)
                        if match:
                            processed_indices.add(int(match.group(1)))
                print(f"Recovered {len(processed_indices)} processed indices")
            except:
                is_file_empty = True

    for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Processing GSM8K"):
        batch_df = df.iloc[i : i + BATCH_SIZE]

        valid_samples = []
        for idx, row in batch_df.iterrows():
            if int(idx) not in processed_indices:
                valid_samples.append({
                    "q_idx": int(idx),
                    "question": row["question"],
                    "answer": row["answer"]
                })

        if not valid_samples:
            continue

        current_batch_actual_size = len(valid_samples)

        prompts = [
            (
                "Please solve this math problem.\n"
                "Please reason step by step.\n"
                "Put your final answer within \\boxed{{}}.\n"
                f"Question: {s['question']}\n"
                f"<think>\n"
            ) for s in valid_samples
        ]

        recorder.rank_buffer.clear()
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                **COT_GEN_CONFIG,
                eos_token_id=stop_id,
                pad_token_id=tokenizer.pad_token_id,
                logits_processor=metrics_processor,
            )

        input_len = inputs.input_ids.shape[-1]
        all_gen_ids = outputs[:, input_len:]

        rank_steps = torch.stack(recorder.rank_buffer).cpu()       # [Step, Batch]


        batch_json_entries = []
        total_generated_steps = rank_steps.shape[0]

        for b_idx in range(current_batch_actual_size):
            cur_gen_ids = all_gen_ids[b_idx]
            valid_mask = cur_gen_ids != tokenizer.pad_token_id
            effective_gen_ids = cur_gen_ids[valid_mask]

            step_mask = valid_mask[:total_generated_steps].cpu()

            cur_rank = rank_steps[step_mask, b_idx].tolist()

            cot_text = tokenizer.decode(effective_gen_ids, skip_special_tokens=False)
            if "</think>" not in cot_text:
                cot_text += "</think>"

            single_result = {
                "question_index": valid_samples[b_idx]["q_idx"],
                "endofthink_rank": cur_rank,
                "question": valid_samples[b_idx]["question"],
                "ground_truth": extract_gsm8k_answer(valid_samples[b_idx]["answer"]),
                "cot_token_ids": effective_gen_ids.tolist(),
            }

            json_string = json.dumps(single_result, ensure_ascii=False, indent=2)
            json_string_indented = "\n".join("  " + line for line in json_string.splitlines())
            batch_json_entries.append(json_string_indented)

        if not is_file_empty and os.path.exists(save_path):
            with open(save_path, "r+b") as f_raw:
                f_raw.seek(0, os.SEEK_END)
                pos = f_raw.tell() - 1
                while pos > 0:
                    f_raw.seek(pos)
                    char = f_raw.read(1)
                    if char in [b']', b'\n', b'\r', b' ']:
                        pos -= 1
                    else:
                        f_raw.seek(pos + 1)
                        f_raw.truncate()
                        break

        with open(save_path, "a", encoding="utf-8") as f:
            if is_file_empty:
                f.write("[\n" + ",\n".join(batch_json_entries) + "\n]")
                is_file_empty = False
            else:
                f.write(",\n" + ",\n".join(batch_json_entries) + "\n]")

        del outputs, inputs
        recorder.rank_buffer.clear()

    print(f"\nDone. Results appended to JSON: {save_path}")

if __name__ == "__main__":
    main()
