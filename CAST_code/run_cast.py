"""Command-line entry point for CAST preparation, training, and inference."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ENTRY_POINTS = {
    "train": ROOT / "train_regressor.py",
    "infer": ROOT / "run_inference.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", *ENTRY_POINTS))
    args = parser.parse_args(sys.argv[1:2])
    remaining = sys.argv[2:]
    if args.stage in ENTRY_POINTS:
        return subprocess.call([sys.executable, str(ENTRY_POINTS[args.stage]), *remaining])

    prepare = argparse.ArgumentParser(prog="run_cast.py prepare")
    prepare.add_argument("--gsm8k-train", required=True, type=Path)
    prepare.add_argument("--model-path", help="Local backbone directory or model ID")
    options = prepare.parse_args(remaining)
    dataset = options.gsm8k_train.resolve()
    if not dataset.is_file():
        prepare.error(f"Dataset file not found: {dataset}")
    environment = dict(os.environ, CAST_GSM8K_TRAIN=str(dataset), CAST_PYTHON=sys.executable)
    if options.model_path:
        model = Path(options.model_path).expanduser()
        environment["CAST_MODEL_PATH"] = str(model.resolve()) if model.exists() else options.model_path
    return subprocess.call(["bash", str(ROOT / "scripts/prepare_ds15b.sh")], env=environment)


if __name__ == "__main__":
    sys.exit(main())
