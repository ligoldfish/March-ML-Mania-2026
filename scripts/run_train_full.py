from __future__ import annotations

import sys
from pathlib import Path
import json
import joblib
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from mania2026.modeling import (
    fit_margin_model,
    fit_prob_model,
    select_feature_columns,
    get_usable_feature_columns,
    tune_margin_params,
    tune_prob_params,
    make_expanding_oof_margin_predictions,
    predict_margin,
)
from mania2026.calibration import MarginToProbCalibrator
from mania2026.bracket import build_bracket_prior_model
from mania2026.config import FEATURE_DIR, MODEL_DIR, REPORT_DIR

def main() -> None:
    for gender in ["M", "W"]:
        df = pd.read_parquet(FEATURE_DIR / f"train_{gender}.parquet")

        candidate_feature_cols = select_feature_columns(df)
        feature_cols = get_usable_feature_columns(df, candidate_feature_cols)

        with open(REPORT_DIR / f"ensemble_weights_{gender}.json", "r", encoding="utf-8") as f:
            weight_info = json.load(f)

        margin_params = tune_margin_params(df, feature_cols)
        prob_params = tune_prob_params(df, feature_cols)

        margin_model = fit_margin_model(df, feature_cols, params=margin_params)
        margin_oof = make_expanding_oof_margin_predictions(df, feature_cols, params=margin_params)
        mask = margin_oof.notna()

        if int(mask.sum()) < 200 or df.loc[mask, "y_win"].nunique() < 2:
            margin_oof = pd.Series(
                predict_margin(margin_model, df, feature_cols),
                index=df.index,
                dtype=float,
            )
            mask = margin_oof.notna()

        calibrator = MarginToProbCalibrator().fit(
            margin_oof.loc[mask].to_numpy(),
            df.loc[mask, "y_win"].to_numpy(),
        )

        prob_model = fit_prob_model(df, feature_cols, params=prob_params)
        bracket_model = build_bracket_prior_model(df)

        joblib.dump(margin_model, MODEL_DIR / f"margin_model_{gender}.joblib")
        joblib.dump(calibrator, MODEL_DIR / f"calibrator_{gender}.joblib")
        joblib.dump(prob_model, MODEL_DIR / f"prob_model_{gender}.joblib")
        joblib.dump(bracket_model, MODEL_DIR / f"bracket_model_{gender}.joblib")

        with open(MODEL_DIR / f"feature_cols_{gender}.txt", "w", encoding="utf-8") as f:
            for c in feature_cols:
                f.write(c + "\n")

        model_meta = {
            "gender": gender,
            "weight_margin": float(weight_info["weight_margin"]),
            "weight_prob": float(weight_info["weight_prob"]),
            "shrink_k": float(weight_info["shrink_k"]),
            "clip_low": float(weight_info["clip_low"]),
            "clip_high": float(weight_info["clip_high"]),
            "p6_alpha": float(weight_info.get("p6_alpha", 0.0)),
            "p6_decay": float(weight_info.get("p6_decay", 1.0)),
            "margin_params": margin_params,
            "prob_params": prob_params,
            "calibrator_fit_rows": int(mask.sum()),
        }

        with open(MODEL_DIR / f"model_meta_{gender}.json", "w", encoding="utf-8") as f:
            json.dump(model_meta, f, ensure_ascii=False, indent=2)

        print(f"[INFO] Saved full models for {gender}")
        print(f"[INFO] Meta: {model_meta}")

if __name__ == "__main__":
    main()