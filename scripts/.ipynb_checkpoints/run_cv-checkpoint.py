from __future__ import annotations

import sys
from pathlib import Path
import json
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from mania2026.validation import season_group_cv, search_best_postprocess, per_season_ensemble_scores
from mania2026.config import FEATURE_DIR, REPORT_DIR, CV_RECENT_N


def main() -> None:
    all_reports = []
    for gender in ["M", "W"]:
        path = FEATURE_DIR / f"train_{gender}.parquet"
        df = pd.read_parquet(path)
        seasons = sorted(df["Season"].unique())
        valid_seasons = seasons[-CV_RECENT_N:] if len(seasons) > CV_RECENT_N else seasons[1:]

        results, oof = season_group_cv(df, valid_seasons=valid_seasons)
        rep_df = pd.DataFrame([r.__dict__ for r in results])
        rep_df["Gender"] = gender

        weight_info = search_best_postprocess(oof)
        best_ens_df = per_season_ensemble_scores(oof, weight_info)
        rep_df = rep_df.merge(best_ens_df.rename(columns={"Season": "season"}), on="season", how="left")

        rep_df.to_csv(REPORT_DIR / f"cv_report_{gender}.csv", index=False)
        oof.to_parquet(REPORT_DIR / f"oof_{gender}.parquet", index=False)
        with open(REPORT_DIR / f"ensemble_weights_{gender}.json", "w", encoding="utf-8") as f:
            json.dump(weight_info, f, ensure_ascii=False, indent=2)

        print(f"\n===== {gender} CV REPORT =====")
        print(rep_df)
        print("\nBest ensemble/postprocess info:")
        print(weight_info)
        all_reports.append(rep_df)

    summary = pd.concat(all_reports, axis=0, ignore_index=True)
    summary.to_csv(REPORT_DIR / "cv_report_all.csv", index=False)


if __name__ == "__main__":
    main()