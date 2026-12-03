"""Download the pinned SegFormer ONNX weights for the optional semantic view.
Kept for its old name: the weights, their address and fingerprint live in
perception/semantic_model.py (also `python3 -m perception.semantic_model`)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perception.semantic_model import MODEL, install  # noqa: E402


if __name__ == '__main__':
    install()
    print(MODEL)
