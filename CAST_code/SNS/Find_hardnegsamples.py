import json

with open("../produce_with_entropy_and_rank/outputs/cot_entropy_and_rank.json", "r", encoding="utf-8") as f:
    cot_data = json.load(f)

output_path = "./Pareto_100/Matched_Target_Tokens.json"

with open("./Pareto_100/Target_Token_Id_pct.json", "r", encoding="utf-8") as f:
    target_token_ids = {int(k) for k in json.load(f).keys()}

with open("shortest_cot_analysis.json", "r", encoding="utf-8") as f:
    shortest_analysis = json.load(f)
    golden_cut_steps = {m["question_index"]: m["shortest_cut_at_step"] for m in shortest_analysis}

metadata_path = "Extracted_Optimization_Data/optimization_metadata.json"
with open(metadata_path, "r", encoding="utf-8") as f:
    all_metadata = json.load(f)

metadata_lookup = {
    (m["question_index"], m["step"]): m
    for m in all_metadata
}

print(f"Loaded {len(metadata_lookup)} feature points from metadata.")

matched_results = []

for item in cot_data:
    q_idx = item["question_index"]
    cot_ids = item.get("cot_token_ids", [])

    cut_step = golden_cut_steps.get(q_idx)
    if cut_step is None:
        continue

    for step_idx in range(len(cot_ids)):
        if step_idx >= cut_step:
            break

        token_id = cot_ids[step_idx]

        if token_id in target_token_ids:
            meta_info = metadata_lookup.get((q_idx, step_idx))

            if meta_info:
                matched_results.append({
                    "question_id": q_idx,
                    "Stepindex": step_idx,
                    "HiddenstateIndex": meta_info.get("hidden_state_index"),
                    "MaxLogit": meta_info.get("max_logit"),
                    "endthinkLogit": meta_info.get("think_end_logit"),
                    "Matched_Token_ID": token_id
                })

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(matched_results, f, indent=2, ensure_ascii=False)

print(f"Done. Matched points extracted: {len(matched_results)}")
print(f"Saved to: {output_path}")
