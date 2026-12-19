"""Shared paths for data preparation scripts.

The generated data lives beside ``data_process`` under ``SAR/data``.  The raw
Qilin export stays outside the repository by default and can be redirected
when moving to another machine.
"""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("QILIN_DATA_ROOT", PROJECT_ROOT / "data"))
RAW_ROOT = Path(os.environ.get("QILIN_RAW_ROOT", "/data/WindSigh/qilin/Qilin"))
