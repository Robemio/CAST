import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from cast import generate_with_cast, load_regressor


ROOT = Path(__file__).resolve().parent
PROMPT = "Please solve this problem.\nPlease reason step by step.\nPut your final answer within \\boxed{{}}.\nQuestion: {question}\n<think>\n"


def parse_args():
    parser = argparse.ArgumentParser(description="Run CAST on a JSONL or Parquet dataset")
    parser.add_argument("--model", required=True, help="Key from configs/models.json")
    parser.add_argument("--model-path", help="Override the public backbone identifier")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--question-field", default="question")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16184)
    parser.add_argument("--qf-percent", type=float)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a CAST regressor checkpoint")
    parser.add_argument("--legacy-rank-history", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    return parser.parse_args()


def load_rows(path):
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path).to_dict("records")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    with (ROOT / "configs/models.json").open() as handle:
        configs = json.load(handle)
    if args.model not in configs:
        raise KeyError(f"Unknown model {args.model!r}; choose from {sorted(configs)}")
    config = configs[args.model]
    model_path = args.model_path or config["model_id"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map=args.device_map, torch_dtype=torch.bfloat16)
    model.eval()
    device = model.get_input_embeddings().weight.device
    regressor, mean, std, threshold = load_regressor(
        args.checkpoint, config["hidden_size"], device)
    eot_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if not eot_ids:
        raise ValueError("Tokenizer does not encode </think>")
    rows = load_rows(args.data)
    if args.limit is not None:
        rows = rows[:args.limit]
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(tqdm(rows)):
            question = row[args.question_field]
            inputs = tokenizer(PROMPT.format(question=question), return_tensors="pt").to(device)
            ids, stats = generate_with_cast(
                model, regressor, inputs.input_ids, eot_ids[-1], tokenizer.eos_token_id,
                mean, std, threshold, args.max_new_tokens,
                config["qf_percent"] if args.qf_percent is None else args.qf_percent,
                args.repetition_penalty, enabled=not args.baseline, legacy_rank_history=args.legacy_rank_history)
            record = {"question_id": row.get("id", index), "question": question,
                      "response": tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=False),
                      "generated_tokens": stats.generated_tokens,
                      "candidate_positions": stats.candidate_positions,
                      "calibrated_positions": stats.calibrated_positions}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

