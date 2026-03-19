from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from mania2026.pipeline import prepare_gender_training_frame
from mania2026.config import FEATURE_DIR


def main() -> None:
    for gender in ["M", "W"]:
        print(f"[INFO] Preparing features for gender={gender}")
        df = prepare_gender_training_frame(gender)
        out_path = FEATURE_DIR / f"train_{gender}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"[INFO] saved: {out_path}, shape={df.shape}")


if __name__ == "__main__":
    main()