import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cast.generation import quantile_confidence


def main():
    assert 0 < quantile_confidence(1.0, 2.0, 3.0) < 1
    assert quantile_confidence(1.9, 2.0, 2.1) > quantile_confidence(1.0, 2.0, 3.0)
    print("CAST core smoke test passed")


if __name__ == "__main__":
    main()

