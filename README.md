# CAST: Calibrating a Single Token to Early Exit CoT Reasoning

CAST uses a lightweight quantile regressor to adjust the end-of-thinking
token logit during decoding. This package contains the paper's CAST
implementation, calibration preparation scripts, and the DeepSeek-R1-Distill-Qwen-1.5B
regressor training entry point.

## Install

Use Python 3.9 or later. Run these commands from a shell to install CAST:

```bash
git clone https://github.com/Robemio/CAST.git
cd CAST
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

Optionally install the local package in editable mode, so that `import cast`
works from any directory:

```bash
python -m pip install -e .
```

## Calibration data and training

Download `train-00000-of-00001.parquet` from the
[GSM8K Main split](https://huggingface.co/datasets/openai/gsm8k/tree/main/main).
The preparation scripts use Bash and a CUDA GPU at `cuda:0`. They run
trajectory generation, truncation scoring, hidden-state extraction, and
selective negative sampling with the
[DeepSeek-R1-Distill-Qwen-1.5B backbone](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B).
Pass a local copy of that backbone with `--model-path` if needed.

```bash
python run_cast.py prepare --gsm8k-train /path/to/train-00000-of-00001.parquet
python run_cast.py train \
  --calibration-data 'CoT_cut_10_hiddenstate/Extracted_Full_Truncation_Data/processed_dataset_truncations_enhancement_hs_softlabel_pos+5neg=0.pt' \
  --negative-data SNS/Pareto_100/HardNegativeSamples_Pareto100.pt \
  --output regressor.pth
```

This recipe retrains the 1.5B regressor. Supply a trained CAST regressor for
the selected backbone, along with the backbone weights and benchmark data.

## Inference

```bash
python run_cast.py infer --model ds-r1-qwen-1.5b \
  --checkpoint regressor.pth --data data/examples.jsonl --output results.jsonl
```

Use a checkpoint trained for the selected backbone. See `configs/models.json`
for supported backbone identifiers and the default rank quantiles.

Add `--legacy-rank-history` for the historical experiment convention that
includes the current position in the rank quantile and uses a strict confidence
threshold. The default follows the rank history and confidence comparison
in Algorithm 1. The generic inference CLI saves raw outputs. It does not
implement all original benchmark scoring, timing, or comparison methods.

## Repository layout

```
cast/                            core implementation (regressor, CAST decoding)
run_cast.py                      CLI for the prepare / train / infer stages
pyproject.toml                   package metadata for `pip install -e .`
configs/models.json              backbone identifiers and default rank quantiles
produce_with_entropy_and_rank/   trajectory generation and truncation scoring
CoT_cut_10_hiddenstate/          hidden-state extraction and label construction
SNS/                             selective negative sampling
data/examples.jsonl              one example input record
```

Each pipeline stage is a standalone script that reads and writes files in its
own directory, so run it from that directory unless you go through
`run_cast.py prepare`, which handles the working directory for you.

## Data and checkpoints

This repository contains CAST code and a sample JSONL input. Get training data
from [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and backbone weights
from the model cards identified in [`configs/models.json`](configs/models.json).
Follow the terms published by each upstream project. Train a regressor with
`python run_cast.py train` or pass a compatible checkpoint through `--checkpoint`.

Use trusted datasets, generation outputs, calibration artifacts, and
checkpoints. The calibration scorer interprets math expressions with SymPy,
and training and inference load PyTorch files with pickle enabled. See the
[security policy](SECURITY.md) for private reporting.

## License

Released under the MIT License. See `LICENSE`.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{cast2027,
  title     = {CAST: Calibrating a Single Token to Early Exit CoT Reasoning},
  author    = {{Authors of AAAI27\_CAST: Calibrating A Single Token to Early Exit CoT Reasoning}},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Machine-readable metadata is in `CITATION.cff`. Contribution guidelines are in
`CONTRIBUTING.md`.
