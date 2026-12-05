import sys
from pathlib import Path

# Make ``support`` importable from unit and acceptance tests (SPEC §11.5).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")
