from __future__ import annotations

import sys
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from mania2026.pipeline import split_submission_pairs_by_gender, build_current_gender_prediction_frame
from mania2026.io_kaggle import build_submission_frame
from mania2026.modeling import predict_margin
from mania2026.sanity import (
    probability_distribution_report,
    build_power_ranking_from_pairs,
    seed_consistency_report,
    antisymmetry_check,
)
from mania2026.bracket import (
    predict_bracket_prior,
    apply_p6_bracket_postprocess,
    bracket_round_report,
    region_strength_report,
)
from mania2026.config import MODEL_DIR, SUBMISSION_DIR, TARGET_SEASON, REPORT_DIR


def load_feature_cols(gender: str) -> list[str]:
    with open(MODEL_DIR / f"feature_cols_{gender}.txt", "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main() -> None:
    base_sub = build_submission_frame(stage=2)[["ID"]].copy()
    split_pairs = split_submission_pairs_by_gender(stage=2)
    final_rows = []

    for gender in ["M", "W"]:
        pairs_df = split_pairs[gender]
        if pairs_df.empty:
            print(f"[WARN] No pairs for gender={gender}")
            continue

        with open(MODEL_DIR / f"model_meta_{gender}.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        feature_cols = load_feature_cols(gender)
        margin_model = joblib.load(MODEL_DIR / f"margin_model_{gender}.joblib")
        calibrator = joblib.load(MODEL_DIR / f"calibrator_{gender}.joblib")
        prob_model = joblib.load(MODEL_DIR / f"prob_model_{gender}.joblib")
        bracket_model = joblib.load(MODEL_DIR / f"bracket_model_{gender}.joblib")

        pred_df = build_current_gender_prediction_frame(gender, pairs_df)
        for c in feature_cols:
            if c not in pred_df.columns:
                pred_df[c] = np.nan

        X = pred_df[feature_cols].copy()
        m_hat = predict_margin(margin_model, pred_df, feature_cols)
        p_margin = calibrator.predict_proba(m_hat)
        p_prob = prob_model.predict_proba(X)[:, 1]
        p_bracket = predict_bracket_prior(bracket_model, pred_df)

        p_base = float(meta["weight_margin"]) * p_margin + float(meta["weight_prob"]) * p_prob
        p_base = 0.5 + float(meta["shrink_k"]) * (p_base - 0.5)
        p_base = np.clip(p_base, float(meta["clip_low"]), float(meta["clip_high"]))

        p = apply_p6_bracket_postprocess(
            p_base=p_base,
            p_bracket=p_bracket,
            rounds=pred_df.get("bracket_earliest_round", pd.Series(np.full(len(pred_df), np.nan))).to_numpy(dtype=float),
            feasible=pred_df.get("bracket_meeting_possible", pd.Series(np.zeros(len(pred_df)))).to_numpy(dtype=float),
            base_alpha=float(meta.get("p6_alpha", 0.0)),
            decay=float(meta.get("p6_decay", 1.0)),
        )
        p = np.clip(p, float(meta["clip_low"]), float(meta["clip_high"]))

        out = pred_df[["ID"]].copy()
        out["Pred"] = p
        final_rows.append(out)

        report = probability_distribution_report(p)
        with open(REPORT_DIR / f"submission_prob_report_{gender}.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        aux = pred_df[["TeamA", "TeamB"]].copy()
        aux["PredAWin"] = p
        aux.to_csv(REPORT_DIR / f"submission_pairs_preds_{gender}.csv", index=False)
        build_power_ranking_from_pairs(aux).to_csv(REPORT_DIR / f"power_ranking_{gender}.csv", index=False)
        antisymmetry_check(aux).to_csv(REPORT_DIR / f"antisymmetry_{gender}.csv", index=False)

        annotated = pred_df.copy()
        annotated["PredAWin"] = p
        annotated["PredBracketPrior"] = p_bracket
        annotated["PredBaseBeforeP6"] = p_base
        annotated.to_csv(REPORT_DIR / f"submission_pairs_annotated_{gender}.csv", index=False)

        if {"SeedA", "SeedB"}.issubset(pred_df.columns):
            tmp = pred_df[["SeedA", "SeedB"]].copy()
            tmp["PredAWin"] = p
            seed_consistency_report(tmp).to_csv(REPORT_DIR / f"seed_consistency_{gender}.csv", index=False)

        bracket_round_report(annotated[[c for c in annotated.columns if c in set(annotated.columns)]])\
            .to_csv(REPORT_DIR / f"bracket_round_report_{gender}.csv", index=False)
        region_strength_report(annotated[[c for c in annotated.columns if c in set(annotated.columns)]])\
            .to_csv(REPORT_DIR / f"region_strength_report_{gender}.csv", index=False)

        # first-round / play-in sanity slices
        if "bracket_earliest_round" in annotated.columns:
            annotated[annotated["bracket_earliest_round"] == 1].to_csv(REPORT_DIR / f"round1_pairs_{gender}.csv", index=False)
            annotated[annotated["bracket_earliest_round"] == 0].to_csv(REPORT_DIR / f"playin_pairs_{gender}.csv", index=False)

        print(f"[INFO] done gender={gender}, n={len(out)}")
        print(f"[INFO] meta={meta}")
        print(f"[INFO] prob_report={report}")

    pred_all = pd.concat(final_rows, axis=0, ignore_index=True) if final_rows else pd.DataFrame(columns=["ID", "Pred"])
    final_sub = base_sub.merge(pred_all, on="ID", how="left")
    final_sub["Pred"] = final_sub["Pred"].fillna(0.5)
    out_path = SUBMISSION_DIR / f"submission_{TARGET_SEASON}.csv"
    final_sub.to_csv(out_path, index=False)
    print(f"[INFO] saved submission: {out_path}")
    print(final_sub.head())


if __name__ == "__main__":
    main()
