"""Where things are: the repository root and the pinned dependencies.

SciPy and the Zenoh client live in vendor/ (tools/install_dependencies.py), not
in the system Python. Importing this module makes them importable.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / 'vendor'
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
