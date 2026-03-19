from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TOP_MASSEY_SYSTEMS


def _latest_system_rows(massey_df: pd.DataFrame, cutoff_day: int) -> pd.DataFrame:
    df = massey_df.copy()
    if "RankingDayNum" not in df.columns:
        raise ValueError("MMasseyOrdinals.csv missing RankingDayNum column")
    df = df[df["RankingDayNum"] <= cutoff_day].copy()
    if df.empty:
        return df
    df = df.sort_values(["Season", "TeamID", "SystemName", "RankingDayNum"])
    return df.groupby(["Season", "TeamID", "SystemName"], as_index=False).tail(1)


def _trend_by_team_system(massey_df: pd.DataFrame, cutoff_day: int, top_systems: list[str]) -> pd.DataFrame:
    df = massey_df.copy()
    df = df[(df["RankingDayNum"] <= cutoff_day) & (df["SystemName"].isin(top_systems))].copy()
    if df.empty:
        return pd.DataFrame(columns=["Season", "TeamID", "massey_trend_mean", "massey_trend_min", "massey_trend_max"])

    rows = []
    for (season, team_id, system_name), g in df.groupby(["Season", "TeamID", "SystemName"]):
        g = g.sort_values("RankingDayNum")
        if len(g) < 2:
            slope = 0.0
            delta = 0.0
        else:
            x = g["RankingDayNum"].to_numpy(dtype=float)
            y = g["OrdinalRank"].to_numpy(dtype=float)
            x = x - x.mean()
            denom = np.sum(x * x)
            slope = 0.0 if denom == 0 else float(np.sum(x * (y - y.mean())) / denom)
            delta = float(y[-1] - y[0])
        rows.append({
            "Season": int(season),
            "TeamID": int(team_id),
            "SystemName": system_name,
            "massey_slope": slope,
            "massey_delta": delta,
        })
    tmp = pd.DataFrame(rows)
    agg = (
        tmp.groupby(["Season", "TeamID"])[["massey_slope", "massey_delta"]]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    agg.columns = [
        "Season", "TeamID",
        "massey_trend_mean", "massey_trend_min", "massey_trend_max",
        "massey_delta_mean", "massey_delta_min", "massey_delta_max",
    ]
    return agg


def build_massey_snapshot_features(
    massey_df: pd.DataFrame,
    team_keys: pd.DataFrame,
    cutoff_day: int,
) -> pd.DataFrame:
    empty_cols = [
        "Season", "TeamID",
        "massey_rank_median", "massey_rank_mean", "massey_rank_min", "massey_rank_max",
        "massey_rank_std", "massey_system_count",
        "massey_top_rank_mean", "massey_top_rank_median", "massey_top_rank_std",
        "massey_trend_mean", "massey_trend_min", "massey_trend_max",
        "massey_delta_mean", "massey_delta_min", "massey_delta_max",
    ] + [f"massey_{sys}_rank" for sys in TOP_MASSEY_SYSTEMS]

    if massey_df is None or massey_df.empty:
        return pd.DataFrame(columns=empty_cols)

    latest = _latest_system_rows(massey_df, cutoff_day)
    if latest.empty:
        return pd.DataFrame(columns=empty_cols)

    overall = (
        latest.groupby(["Season", "TeamID"])["OrdinalRank"]
        .agg(["median", "mean", "min", "max", "std", "count"])
        .reset_index()
        .rename(columns={
            "median": "massey_rank_median",
            "mean": "massey_rank_mean",
            "min": "massey_rank_min",
            "max": "massey_rank_max",
            "std": "massey_rank_std",
            "count": "massey_system_count",
        })
    )
    overall["massey_rank_std"] = overall["massey_rank_std"].fillna(0.0)

    top_df = latest[latest["SystemName"].isin(TOP_MASSEY_SYSTEMS)].copy()
    top_agg = (
        top_df.groupby(["Season", "TeamID"])["OrdinalRank"]
        .agg(["mean", "median", "std"])
        .reset_index()
        .rename(columns={
            "mean": "massey_top_rank_mean",
            "median": "massey_top_rank_median",
            "std": "massey_top_rank_std",
        })
    )
    if not top_agg.empty:
        top_agg["massey_top_rank_std"] = top_agg["massey_top_rank_std"].fillna(0.0)

    pivot = top_df.pivot_table(index=["Season", "TeamID"], columns="SystemName", values="OrdinalRank", aggfunc="last").reset_index()
    pivot.columns = ["Season", "TeamID"] + [f"massey_{c}_rank" for c in pivot.columns[2:]]

    trend = _trend_by_team_system(massey_df, cutoff_day, TOP_MASSEY_SYSTEMS)

    out = team_keys.copy()
    out = out.merge(overall, on=["Season", "TeamID"], how="left")
    out = out.merge(top_agg, on=["Season", "TeamID"], how="left")
    out = out.merge(pivot, on=["Season", "TeamID"], how="left")
    out = out.merge(trend, on=["Season", "TeamID"], how="left")

    for c in out.columns:
        if c.startswith("massey_") and out[c].dtype.kind in "fc":
            out[c] = out[c].astype(float)
    return out
