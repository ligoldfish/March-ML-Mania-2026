from __future__ import annotations

import numpy as np
import pandas as pd


def probability_distribution_report(p: np.ndarray) -> dict[str, float]:
    p = np.asarray(p, dtype=float)
    return {
        "min": float(np.min(p)),
        "p01": float(np.quantile(p, 0.01)),
        "p05": float(np.quantile(p, 0.05)),
        "median": float(np.median(p)),
        "p95": float(np.quantile(p, 0.95)),
        "p99": float(np.quantile(p, 0.99)),
        "max": float(np.max(p)),
        "mean": float(np.mean(p)),
        "std": float(np.std(p)),
    }


def antisymmetry_check(df: pd.DataFrame) -> pd.DataFrame:
    """
    需要输入列: TeamA, TeamB, PredAWin
    输出每对 (A,B)/(B,A) 的 p_ab + p_ba 偏差
    """
    if df.empty or not {"TeamA", "TeamB", "PredAWin"}.issubset(df.columns):
        return pd.DataFrame(columns=["TeamA", "TeamB", "PredAWin", "PredBWin", "sum_prob", "abs_error"])

    left = df[["TeamA", "TeamB", "PredAWin"]].copy()
    right = df[["TeamA", "TeamB", "PredAWin"]].copy().rename(
        columns={"TeamA": "TeamB", "TeamB": "TeamA", "PredAWin": "PredBWin"}
    )
    merged = left.merge(right, on=["TeamA", "TeamB"], how="inner")
    merged["sum_prob"] = merged["PredAWin"] + merged["PredBWin"]
    merged["abs_error"] = (merged["sum_prob"] - 1.0).abs()
    return merged.sort_values("abs_error", ascending=False).reset_index(drop=True)


def build_power_ranking_from_pairs(pairs_df: pd.DataFrame) -> pd.DataFrame:
    a = pairs_df[["TeamA", "PredAWin"]].rename(columns={"TeamA": "TeamID", "PredAWin": "WinProb"})
    b = pairs_df[["TeamB", "PredAWin"]].copy()
    b["WinProb"] = 1.0 - b["PredAWin"]
    b = b.rename(columns={"TeamB": "TeamID"})[["TeamID", "WinProb"]]

    all_rows = pd.concat([a, b], axis=0, ignore_index=True)

    out = (
        all_rows.groupby("TeamID")["WinProb"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    out.columns = ["TeamID", "AvgPredWinProb", "StdPredWinProb", "PairCount"]
    out["StdPredWinProb"] = out["StdPredWinProb"].fillna(0.0)

    return out.sort_values("AvgPredWinProb", ascending=False).reset_index(drop=True)


def seed_consistency_report(df: pd.DataFrame) -> pd.DataFrame:
    if not {"SeedA", "SeedB", "PredAWin"}.issubset(df.columns):
        return pd.DataFrame(columns=["bucket", "n", "mean_prob", "win_rate_for_better_seed_if_A_is_better"])

    tmp = df.copy()
    tmp = tmp[tmp["SeedA"].notna() & tmp["SeedB"].notna()].copy()
    if tmp.empty:
        return pd.DataFrame(columns=["bucket", "n", "mean_prob", "win_rate_for_better_seed_if_A_is_better"])

    tmp["seed_gap"] = (tmp["SeedA"] - tmp["SeedB"]).abs()
    tmp["A_better_seed"] = (tmp["SeedA"] < tmp["SeedB"]).astype(float)
    tmp["prob_better_seed"] = np.where(tmp["A_better_seed"] == 1, tmp["PredAWin"], 1.0 - tmp["PredAWin"])

    bins = pd.cut(
        tmp["seed_gap"],
        bins=[-0.1, 0.5, 1.5, 3.5, 7.5, 20.0],
        labels=["0", "1", "2-3", "4-7", "8+"],
    )
    tmp["bucket"] = bins.astype(str)

    rep = (
        tmp.groupby("bucket")["prob_better_seed"]
        .agg(["count", "mean"])
        .reset_index()
    )
    rep.columns = ["bucket", "n", "mean_prob"]

    return rep.sort_values("bucket").reset_index(drop=True)