import json
import os

def process_and_save_data(input_filename, output_filename):
    if not os.path.exists(input_filename):
        print(f"Error: file not found: {input_filename}")
        return

    try:
        with open(input_filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError:
        print("Error: invalid JSON in source file")
        return

    processed_list = []

    for item in data:
        q_idx = item.get("question_index", 0)

        for test in item.get("truncation_tests", []):
            samples = test.get("samples", [])

            if samples:
                avg_content_len = sum(s.get("content_token_len", 0) for s in samples) / len(samples)
                total_path_len = avg_content_len + 20
            else:
                avg_content_len = 0
                total_path_len = 0

            entry = {
                "question_index": q_idx,
                "cut_at_step": test.get("cut_at_step", 0),
                "cut_at_absolute_rank": test.get("rank_of_think", 0),
                "avg_content_token_len": round(avg_content_len, 2),
                "total_path_len": round(total_path_len, 2),
                "pass_rate": test.get("pass_at_4_rate", 0.0)
            }
            processed_list.append(entry)

    output_dir = "Dataset_Information"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_path = os.path.join(output_dir, "all_truncation_stats.json")

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(processed_list, f, indent=2, ensure_ascii=False)
        print(f"Saved to {output_path}")
    except Exception as e:
        print(f"Failed to save file: {e}")

if __name__ == "__main__":
    INPUT_FILE = "../produce_with_entropy_and_rank/outputs/endofthink_rank_regen_perfect.json"
    OUTPUT_FILE = "Dataset_Information/all_truncation_stats.json"


    process_and_save_data(INPUT_FILE, OUTPUT_FILE)
