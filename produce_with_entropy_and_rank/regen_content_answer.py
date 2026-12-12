import json
import os
import re
import torch
import numpy as np
import pandas as pd
import sympy
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from math_verify import parse, LatexExtractionConfig

MODEL_PATH = os.environ.get("CAST_MODEL_PATH", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
INPUT_JSON = "outputs/cot_entropy_and_rank.json"
SAVE_PATH = "outputs/endofthink_rank_regen_content_answer.json"

VERIFIED_OUTPUT = "outputs/endofthink_rank_regen_perfect.json"

BATCH_SIZE = 4

QUESTION_BATCH_SIZE = 5

ANS_GEN_CONFIG = {
    "max_new_tokens": 50,
    "do_sample": False,
    "temperature": None,
    "top_p": None,
    "num_return_sequences": 1,
}

CONTENT_GEN_CONFIG = {
    "max_new_tokens": 1.5*1024,
    "do_sample": True,
    "temperature": 0.6,
    "top_p": 0.95,
    "num_return_sequences": BATCH_SIZE,
}

def normalize_numeric_string(val_str):
    if val_str is None: return None
    try:
        clean_val = re.sub(r"[^0-9.\-+]", "", str(val_str))
        if not clean_val: return str(val_str)
        num = float(clean_val)
        return str(int(num)) if num == int(num) else str(num)
    except: return str(val_str)

def is_correct(pred, gold):
    try:
        return float(pred) == float(gold)
    except:
        return str(pred).strip() == str(gold).strip()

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

def regenerate():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        # device_map="auto",
        device_map={"":"cuda:0"},
        torch_dtype=torch.bfloat16,
    )
    model_device = next(model.parameters()).device

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)


    temp_results = {}
    for resume_path in (SAVE_PATH.replace("answer.json", "answer1.json"),
                        SAVE_PATH.replace("answer.json", "answer2.json"), SAVE_PATH):
        if not os.path.exists(resume_path):
            continue
        print("Existing result file found, loading...")
        with open(resume_path, "r", encoding="utf-8") as f:
            existing_data = json.load(f)
            for r in existing_data:
                temp_results[r["question_index"]] = r

    task_pool = []
    for item in data:
        q_idx = item["question_index"]
        rank_trace = np.array(item["endofthink_rank"])
        top_10_positions = np.argsort(rank_trace)[:10]

        done_pos = []
        if q_idx in temp_results:
            done_pos = [t["cut_at_step"] for t in temp_results[q_idx]["truncation_tests"]]

        for pos in top_10_positions:
            if int(pos) not in done_pos:
                task_pool.append({"item": item, "pos": int(pos)})

    print(f"Task pool built: {len(task_pool)} pending units (question + cut point)")

    stop_str = "<｜end▁of▁sentence｜>"
    stop_tokens = tokenizer.encode(stop_str, add_special_tokens=False)
    stop_id = stop_tokens[-1] if stop_tokens else tokenizer.eos_token_id
    combined_eos = list(set([tokenizer.eos_token_id, stop_id, 151643, 151645]))

    for i in tqdm(range(0, len(task_pool), QUESTION_BATCH_SIZE), desc="Batch Processing"):
        batch_tasks = task_pool[i : i + QUESTION_BATCH_SIZE]

        current_prompts = []
        for task in batch_tasks:
            item = task["item"]
            pos = task["pos"]
            truncated_ids = item["cot_token_ids"][:pos]
            truncated_cot_text = tokenizer.decode(truncated_ids, skip_special_tokens=False)

            if "</think>" not in truncated_cot_text:
                truncated_cot_text += "</think>"

            p = (
                "Please solve this math problem.\n"
                "Please reason step by step.\n"
                "Put your final answer within \\boxed{{}}.\n"
                "If the problem asks for a specific unit, convert any compound results into a single numerical value.\n"
                f"Question: {item['question']}\n"
                f"<think>\n{truncated_cot_text}\n\n"
            )
            current_prompts.append(p)

        inputs_c = tokenizer(current_prompts, return_tensors="pt", padding=True).to(model_device)
        input_c_len = inputs_c.input_ids.shape[-1]

        with torch.no_grad():
            out_c = model.generate(
                **inputs_c,
                **CONTENT_GEN_CONFIG,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=combined_eos,
            )

        extraction_prompts = []
        all_content_texts = []

        for idx in range(len(batch_tasks)):
            for s_idx in range(BATCH_SIZE):
                global_idx = idx * BATCH_SIZE + s_idx
                c_ids = out_c[global_idx][input_c_len:]
                c_text = tokenizer.decode(c_ids, skip_special_tokens=False)
                all_content_texts.append(c_text)

                p_extract = (
                    f"{current_prompts[idx]}{c_text}\n\n"
                    "--- SYSTEM INSTRUCTION ---\n"
                    "You are a rigorous mathematical answer extraction assistant.\n"
                    "Based on the reasoning provided above, extract the final answer according to these rules:\n"
                    "1. FORMAT: Output ONLY the \\boxed{{}} and its content. Do not provide any explanations.\n"
                    "2. CONVERSION: If the problem asks for a specific unit, convert any compound results into a single numerical value.\n"
                    "3. CLEANLINESS: For AIME problems, the answer must be an integer between 000 and 999. Do not include units inside the \\boxed{{}}.\n"
                    "Now, provide the final result:\n"
                    "The Final Answer is: "
                )
                extraction_prompts.append(p_extract)

        inputs_a = tokenizer(extraction_prompts, return_tensors="pt", padding=True).to(model_device)
        input_a_len = inputs_a.input_ids.shape[-1]

        with torch.no_grad():
            out_a = model.generate(
                **inputs_a,
                **ANS_GEN_CONFIG,
                pad_token_id=tokenizer.eos_token_id,
            )

        for idx, task in enumerate(batch_tasks):
            item = task["item"]
            q_idx = item["question_index"]
            gt = item["ground_truth"]
            pos = task["pos"]
            cot_token_ids = item["cot_token_ids"]

            current_truncated_ids = cot_token_ids[:pos]
            current_truncated_text = tokenizer.decode(current_truncated_ids, skip_special_tokens=False)

            if q_idx not in temp_results:
                temp_results[q_idx] = {
                    "question_index": q_idx,
                    "original_correct": item.get("correct", None),
                    "truncation_tests": []
                }

            correct_count = 0
            batch_samples = []

            for s_idx in range(BATCH_SIZE):
                g_idx = idx * BATCH_SIZE + s_idx

                sample_text = tokenizer.decode(out_a[g_idx][input_a_len:], skip_special_tokens=True)
                sample_pred_ans = extract_answer(sample_text)

                sample_pred_content = extract_from_content(all_content_texts[g_idx])

                sample_is_correct = is_correct(sample_pred_ans, gt)
                if not sample_is_correct:
                    sample_is_correct = is_correct(sample_pred_content, gt)
                if not sample_is_correct:
                    sample_pred_CoT = extract_from_content(current_truncated_text)
                    sample_is_correct = is_correct(sample_pred_CoT, gt)

                if sample_is_correct:
                    correct_count += 1

                batch_samples.append({
                    "sample_index": s_idx,
                    "cut_token": tokenizer.decode([cot_token_ids[pos]], skip_special_tokens=False),
                    "content_token_len": len(out_c[g_idx][input_c_len:]),
                    "content_text": all_content_texts[g_idx],
                    "answer_text": sample_text,
                    "extracted_answer_ans": sample_pred_ans,
                    "extracted_answer_content": sample_pred_content,
                    "is_correct": sample_is_correct,
                })

            temp_results[q_idx]["truncation_tests"].append({
                "cut_at_step": int(pos),
                "rank_of_think": int(np.array(item["endofthink_rank"])[pos]),
                "pass_at_4_rate": correct_count / BATCH_SIZE,
                "samples": batch_samples
            })

        del out_c, out_a, inputs_c, inputs_a

        import gc
        gc.collect()

        with open(SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(list(temp_results.values()), f, indent=2, ensure_ascii=False)

    return sorted(temp_results.values(), key=lambda row: row["question_index"]), tokenizer


def extract_and_verify(text, ground_truth):
    if not text or ground_truth is None:
        return "", False

    text = text.replace(r'\!', '').replace(r'\,', '').replace(r'\;', '').replace(r'\ ', '')

    ans = ""
    match_boxed = re.findall(r"\\boxed\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", text, re.S)
    if match_boxed:
        ans = match_boxed[-1].strip()

    if not ans:
        match_dollar = re.findall(r"\$([^$]+)\$", text)
        if match_dollar:
            ans = match_dollar[-1].strip()

    if not ans:
        potential_numbers = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)

        if potential_numbers:
            for num_str in reversed(potential_numbers):
                clean_num = num_str.replace(",", "")
                if not ans: ans = num_str

                _, is_match = _check_equivalence(clean_num, str(ground_truth))
                if is_match:
                    return num_str, True
        else:
            lines = [l.strip() for l in text.split('\n') if l.strip()]
            if lines: ans = lines[-1]

    if not ans: return "", False

    return _check_equivalence(ans, str(ground_truth))

def _check_equivalence(ans_str, gt_str):
    """Clean, normalize and check equivalence with SymPy."""
    import sympy

    def super_clean(s):
        s = s.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac')
        s = s.replace(r'\left(', '(').replace(r'\right)', ')')
        s = s.replace(r'\left[', '[').replace(r'\right]', ']')
        s = s.replace(r'\left\{', '{').replace(r'\right\}', '}')
        s = s.replace(r'\!', '').replace(r'\,', '').replace(r'\;', '').replace(r'\ ', '')
        s = re.sub(r'_\{(\d+)\}', r'_\1', s)
        s = re.sub(r'\\sqrt([0-9a-zA-Z])', r'\\sqrt{\1}', s)
        s = re.sub(r'\\(?:text|mathrm|mathbf|rm|bold|italic|underline|operatornamewithlimits|operatorname)\s*\{([^}]*)\}', r'\1', s)
        s = s.replace(r'\$', '').replace('$', '')
        s = re.sub(r'[a-zA-Z]\s*(?:\\in|in|=|∈)\s*', '', s)
        s = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s)
        for token in [r'\degree', r'^\circ', '°', 'deg', 'degree', 'units', '%', ' ']:
            s = s.replace(token, '')
        s = s.replace(r'\pi', 'pi').replace('±', '+-').rstrip('.').lower()
        return s.strip()

    def math_normalize(s):
        s = re.sub(r'\\frac([0-9])\{', r'\\frac{\1}{', s)
        s = re.sub(r'\\frac([0-9])([0-9])', r'\\frac{\1}{\2}', s)
        while r'frac' in s:
            new_s = re.sub(r'\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}', r'((\1)/(\2))', s)
            if new_s == s: break
            s = new_s
        s = re.sub(r'\\sqrt\{([^}]*)\}', r'((\1)**0.5)', s)
        s = s.replace('^', '**').replace('{', '(').replace('}', ')')
        s = s.replace('\\', '')
        return s

    c_ans = super_clean(ans_str)
    c_gt = super_clean(gt_str)
    if c_ans == c_gt: return ans_str, True

    try:
        if any(char in c_ans for char in [',', '_']):
            def to_standard_list(string):
                inner = string.replace('(', '').replace(')', '').replace('[', '').replace(']', '')
                parts = re.split(r'[;,\s]+', inner)
                return [sympy.simplify(math_normalize(p)) for p in parts if p]
            if to_standard_list(c_ans) == to_standard_list(c_gt):
                return ans_str, True

        s_ans = math_normalize(c_ans)
        s_gt = math_normalize(c_gt)
        expr_ans = sympy.sympify(s_ans)
        expr_gt = sympy.sympify(s_gt)

        if sympy.simplify(expr_ans - expr_gt) == 0 or abs(expr_ans.evalf() - expr_gt.evalf()) < 1e-7:
            return ans_str, True
    except:
        pass
    return ans_str, False

def extract_gsm8k_gt_raw(answer_text):
    """
    Robust GSM8K answer extraction, following common evaluation
    libraries (e.g. vLLM, LightEval).
    """
    if "####" not in answer_text:
        return None

    target = answer_text.split("####")[-1].strip()

    target = target.replace(",", "")

    numbers = re.findall(r"[-+]?\d*\.?\d+", target)

    if not numbers:
        return None

    raw_val = numbers[-1]

    try:
        val = float(raw_val)
        if val == int(val):
            return str(int(val))
        else:
            return format(val, 'g')
    except:
        return raw_val

def get_real_token_len(text, tokenizer, stop_str="<｜end▁of▁sentence｜>"):
    if not text: return 0
    clean_text = text.replace(stop_str, "").strip()
    return len(tokenizer.encode(clean_text, add_special_tokens=False))

def verify_truncations(results, tokenizer, dataset_path):
    """Recheck generated answers against the original GSM8K targets."""
    df = pd.read_parquet(dataset_path)
    gt_lookup = {}
    for _, row in df.iterrows():
        q_text = row['question'].strip()
        gt_lookup[q_text] = extract_gsm8k_gt_raw(row['answer'])

    print("Running deep verification and correction...")
    new_results = []

    for item in tqdm(results, desc="Processing"):
        q_content = item.get("question", "").strip()

        raw_gt = None
        if q_content in gt_lookup:
            raw_gt = gt_lookup[q_content]
        else:
            try:
                idx = int(item["question_index"])
                raw_gt = extract_gsm8k_gt_raw(df.iloc[idx]["answer"])
            except: pass

        reordered_item = {
            "question_index": item.get("question_index"),
            "gt": raw_gt,
            "question": item.get("question"),
            "original_correct": item.get("original_correct"),
            "truncation_tests": item.get("truncation_tests", [])
        }
        for k, v in item.items():
            if k not in reordered_item:
                reordered_item[k] = v

        if "truncation_tests" in reordered_item:
            for test in reordered_item["truncation_tests"]:
                correct_count = 0
                samples = test.get("samples", [])

                for sample in samples:
                    content_text = sample.get("content_text", "")
                    answer_text = sample.get("answer_text", "")
                    sample["content_token_len"] = get_real_token_len(content_text, tokenizer)

                    ans_val, is_corr = extract_and_verify(answer_text, raw_gt)

                    if not ans_val or ans_val.strip() == "":
                        first_num_match = re.search(r"[-+]?\d[\d,]*\.?\d*", answer_text)
                        if first_num_match:
                            potential_ans = first_num_match.group().replace(",", "")
                            temp_val, temp_corr = extract_and_verify(potential_ans, raw_gt)
                            if temp_corr:
                                ans_val, is_corr = temp_val, True

                    if not is_corr:
                        ans_val_content, is_corr_content = extract_and_verify(content_text, raw_gt)

                        if not ans_val_content or ans_val_content.strip() == "":
                            all_nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", content_text)
                            if all_nums:
                                last_num = all_nums[-1]
                                temp_val, temp_corr = extract_and_verify(last_num, raw_gt)
                                if temp_corr:
                                    ans_val_content, is_corr_content = temp_val, True

                        if is_corr_content:
                            ans_val = ans_val_content
                            is_corr = True

                    sample["extracted_answer_ans"] = ans_val
                    sample["is_correct"] = is_corr
                    if is_corr: correct_count += 1

                if len(samples) > 0:
                    test["pass_at_4_rate"] = correct_count / len(samples)

        new_results.append(reordered_item)

    print(f"Saving to: {VERIFIED_OUTPUT}")
    os.makedirs(os.path.dirname(VERIFIED_OUTPUT), exist_ok=True)
    with open(VERIFIED_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(new_results, f, indent=2, ensure_ascii=False)

    print("Verification finished.")

if __name__ == "__main__":
    rows, tokenizer = regenerate()
    with open(os.path.join(os.path.dirname(SAVE_PATH), "merged_output.json"), "w", encoding="utf-8") as output:
        json.dump(rows, output, ensure_ascii=False, indent=2)
    verify_truncations(rows, tokenizer, os.environ["CAST_GSM8K_TRAIN"])
