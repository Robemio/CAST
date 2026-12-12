from dataclasses import dataclass

import numpy as np
import torch

from .model import quantile_confidence


@dataclass
class GenerationStats:
    generated_tokens: int = 0
    candidate_positions: int = 0
    calibrated_positions: int = 0


def _apply_repetition_penalty(logits, token_ids, penalty):
    if penalty == 1.0:
        return
    scores = torch.gather(logits, 1, token_ids)
    scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    logits.scatter_(1, token_ids, scores)


def generate_with_cast(model, regressor, input_ids, target_token_id, eos_token_id,
                       mean, std, confidence_threshold, max_new_tokens=16184,
                       qf_percent=10.0, repetition_penalty=1.1, enabled=True, legacy_rank_history=False):
    """Greedy single-example decoding with CAST EoT calibration."""
    if input_ids.shape[0] != 1:
        raise ValueError("CAST reference inference supports batch size 1")
    generated = input_ids
    prompt_length = input_ids.shape[1]
    past_key_values = None
    ranks = []
    thinking_finished = False
    stats = GenerationStats()

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            model_input = generated if past_key_values is None else generated[:, -1:]
            outputs = model(model_input, past_key_values=past_key_values,
                            use_cache=True, output_hidden_states=True)
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :].clone()
            target_logit = logits[0, target_token_id]
            rank = int(torch.sum(logits > target_logit).item() + 1)
            if legacy_rank_history:
                ranks.append(rank)
            rank_threshold = float(np.percentile(ranks, qf_percent)) if ranks else float("inf")
            if not legacy_rank_history:
                ranks.append(rank)
            _apply_repetition_penalty(logits, generated, repetition_penalty)

            if enabled and not thinking_finished and rank <= rank_threshold:
                stats.candidate_positions += 1
                hidden = outputs.hidden_states[-1][:, -1, :].to(mean.dtype)
                prediction = regressor((hidden - mean) / (std + 1e-6)).squeeze(0).float()
                low, median, high = prediction.tolist()
                confidence = quantile_confidence(low, median, high)
                passes_confidence = confidence > confidence_threshold if legacy_rank_history else confidence >= confidence_threshold
                if passes_confidence and median > 0:
                    logits[0, target_token_id] += median
                    stats.calibrated_positions += 1

            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            next_id = int(next_token.item())
            thinking_finished = thinking_finished or next_id == target_token_id
            generated = torch.cat((generated, next_token), dim=-1)
            if eos_token_id is not None and next_id == eos_token_id:
                break

    stats.generated_tokens = generated.shape[1] - prompt_length
    return generated, stats

