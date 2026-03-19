from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(num: pd.Series | float, den: pd.Series | float) -> pd.Series | float:
    den_arr = den.replace(0, np.nan) if isinstance(den, pd.Series) else (np.nan if den == 0 else den)
    return num / den_arr


def add_boxscore_rate_features(team_game_log: pd.DataFrame) -> pd.DataFrame:
    df = team_game_log.copy()
    poss = df["Poss"].replace(0, np.nan)

    df["FG2M"] = df["FGM"] - df["FGM3"]
    df["FG2A"] = df["FGA"] - df["FGA3"]
    df["OppFG2M"] = df["OppFGM"] - df["OppFGM3"]
    df["OppFG2A"] = df["OppFGA"] - df["OppFGA3"]

    df["eFG"] = _safe_div(df["FGM"] + 0.5 * df["FGM3"], df["FGA"])
    df["TS"] = _safe_div(df["Score"], 2.0 * (df["FGA"] + 0.44 * df["FTA"]))
    df["FG2_pct"] = _safe_div(df["FG2M"], df["FG2A"])
    df["FG3_pct"] = _safe_div(df["FGM3"], df["FGA3"])
    df["FT_pct"] = _safe_div(df["FTM"], df["FTA"])

    df["TOV_rate"] = _safe_div(df["TO"], poss)
    df["AST_rate"] = _safe_div(df["Ast"], poss)
    df["STL_rate"] = _safe_div(df["Stl"], poss)
    df["BLK_rate"] = _safe_div(df["Blk"], poss)
    df["PF_rate"] = _safe_div(df["PF"], poss)

    df["ORB_rate"] = _safe_div(df["OR"], df["OR"] + df["OppDR"])
    df["DRB_rate"] = _safe_div(df["DR"], df["DR"] + df["OppOR"])
    df["FTR"] = _safe_div(df["FTA"], df["FGA"])
    df["FTM_per_poss"] = _safe_div(df["FTM"], poss)
    df["FG3_share"] = _safe_div(df["FGA3"], df["FGA"])

    df["opp_eFG"] = _safe_div(df["OppFGM"] + 0.5 * df["OppFGM3"], df["OppFGA"])
    df["opp_TS"] = _safe_div(df["OppScore"], 2.0 * (df["OppFGA"] + 0.44 * df["OppFTA"]))
    df["opp_FG2_pct"] = _safe_div(df["OppFG2M"], df["OppFG2A"])
    df["opp_FG3_pct"] = _safe_div(df["OppFGM3"], df["OppFGA3"])
    df["opp_FT_pct"] = _safe_div(df["OppFTM"], df["OppFTA"])

    df["opp_TOV_rate"] = _safe_div(df["OppTO"], poss)
    df["opp_AST_rate"] = _safe_div(df["OppAst"], poss)
    df["opp_STL_rate"] = _safe_div(df["OppStl"], poss)
    df["opp_BLK_rate"] = _safe_div(df["OppBlk"], poss)
    df["opp_PF_rate"] = _safe_div(df["OppPF"], poss)

    df["opp_ORB_rate"] = _safe_div(df["OppOR"], df["OppOR"] + df["DR"])
    df["opp_DRB_rate"] = _safe_div(df["OppDR"], df["OppDR"] + df["OR"])
    df["opp_FTR"] = _safe_div(df["OppFTA"], df["OppFGA"])
    df["opp_FTM_per_poss"] = _safe_div(df["OppFTM"], poss)
    df["opp_FG3_share"] = _safe_div(df["OppFGA3"], df["OppFGA"])

    df["off_rating"] = 100.0 * _safe_div(df["Score"], poss)
    df["def_rating"] = 100.0 * _safe_div(df["OppScore"], poss)
    df["net_rating"] = df["off_rating"] - df["def_rating"]

    df["home_flag"] = (df["Loc"] == "H").astype(float)
    df["away_flag"] = (df["Loc"] == "A").astype(float)
    df["neutral_flag"] = (df["Loc"] == "N").astype(float)
    return df


def _window_slice(g: pd.DataFrame, cutoff_day: int, day_window: int | None) -> pd.DataFrame:
    if day_window is None:
        return g[g["DayNum"] <= cutoff_day].copy()
    lo = cutoff_day - day_window
    return g[(g["DayNum"] > lo) & (g["DayNum"] <= cutoff_day)].copy()


def _linear_trend(x: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 2:
        return np.nan
    x = x.astype(float)
    y = y.astype(float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(y) < 2:
        return np.nan
    x = x - x.mean()
    denom = np.sum(x * x)
    if denom == 0:
        return 0.0
    return float(np.sum(x * (y - y.mean())) / denom)


def build_team_season_snapshots(
    game_log_with_rates: pd.DataFrame,
    windows: dict[str, int | None],
    cutoff_day: int,
) -> pd.DataFrame:
    df = game_log_with_rates.copy()
    df = df[df["DayNum"] <= cutoff_day].copy()
    df = df.sort_values(["Season", "TeamID", "DayNum"]).reset_index(drop=True)

    base_cols = [
        "Win", "Margin", "Score", "OppScore", "Poss",
        "eFG", "TS", "FG2_pct", "FG3_pct", "FT_pct",
        "TOV_rate", "AST_rate", "STL_rate", "BLK_rate", "PF_rate",
        "ORB_rate", "DRB_rate", "FTR", "FTM_per_poss", "FG3_share",
        "opp_eFG", "opp_TS", "opp_FG2_pct", "opp_FG3_pct", "opp_FT_pct",
        "opp_TOV_rate", "opp_AST_rate", "opp_STL_rate", "opp_BLK_rate", "opp_PF_rate",
        "opp_ORB_rate", "opp_DRB_rate", "opp_FTR", "opp_FTM_per_poss", "opp_FG3_share",
        "off_rating", "def_rating", "net_rating",
    ]

    trend_cols = ["Margin", "off_rating", "def_rating", "net_rating", "eFG", "opp_eFG", "TOV_rate", "ORB_rate", "FTR"]
    sum_cols = ["Score", "OppScore", "Poss", "OR", "DR", "TO", "Ast", "Stl", "Blk", "PF", "FTM", "FTA", "FGM", "FGA", "FGM3", "FGA3"]

    rows = []
    for (season, team_id), g in df.groupby(["Season", "TeamID"], sort=True):
        row = {"Season": int(season), "TeamID": int(team_id)}
        full_hist = g[g["DayNum"] <= cutoff_day].copy()
        row["games_played"] = float(len(full_hist))
        row["last_day_played"] = float(full_hist["DayNum"].max()) if len(full_hist) else np.nan
        row["rest_days"] = float(cutoff_day - full_hist["DayNum"].max()) if len(full_hist) else np.nan

        for win_name, day_window in windows.items():
            gw = _window_slice(g, cutoff_day, day_window)
            row[f"n_games__{win_name}"] = float(len(gw))
            if len(gw) == 0:
                for col in base_cols:
                    row[f"{col}__{win_name}_mean"] = np.nan
                    row[f"{col}__{win_name}_std"] = np.nan
                for col in trend_cols:
                    row[f"{col}__{win_name}_trend"] = np.nan
                for col in sum_cols:
                    row[f"{col}__{win_name}_sum"] = np.nan
                for col in ["Margin", "net_rating", "eFG", "opp_eFG", "TOV_rate", "ORB_rate", "FTR"]:
                    row[f"{col}__{win_name}_last1"] = np.nan
                    row[f"{col}__{win_name}_last3_mean"] = np.nan
                continue

            for col in base_cols:
                row[f"{col}__{win_name}_mean"] = float(gw[col].mean())
                row[f"{col}__{win_name}_std"] = float(gw[col].std(ddof=0)) if len(gw) > 1 else 0.0

            for col in trend_cols:
                row[f"{col}__{win_name}_trend"] = _linear_trend(gw["DayNum"].to_numpy(), gw[col].to_numpy())

            for col in sum_cols:
                row[f"{col}__{win_name}_sum"] = float(gw[col].sum())

            tail1 = gw.tail(1)
            tail3 = gw.tail(min(3, len(gw)))
            for col in ["Margin", "net_rating", "eFG", "opp_eFG", "TOV_rate", "ORB_rate", "FTR"]:
                row[f"{col}__{win_name}_last1"] = float(tail1[col].iloc[-1]) if tail1[col].notna().any() else np.nan
                row[f"{col}__{win_name}_last3_mean"] = float(tail3[col].mean()) if tail3[col].notna().any() else np.nan

        rows.append(row)

    out = pd.DataFrame(rows)
    out = out.sort_values(["Season", "TeamID"]).reset_index(drop=True)
    return out


def build_conference_tourney_snapshot_features(
    conf_tourney_games: pd.DataFrame,
    cutoff_day: int,
) -> pd.DataFrame:
    cols = [
        "Season", "TeamID", "conf_tourney_games", "conf_tourney_wins", "conf_tourney_losses",
        "conf_tourney_win_pct", "conf_tourney_last_day", "conf_tourney_rest_days",
        "conf_tourney_is_champion", "conf_tourney_played",
    ]
    if conf_tourney_games is None or conf_tourney_games.empty:
        return pd.DataFrame(columns=cols)

    df = conf_tourney_games.copy()
    df = df[df["DayNum"] <= cutoff_day].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    winner_rows = df[["Season", "DayNum", "ConfAbbrev", "WTeamID"]].copy()
    winner_rows = winner_rows.rename(columns={"WTeamID": "TeamID"})
    winner_rows["Win"] = 1.0

    loser_rows = df[["Season", "DayNum", "ConfAbbrev", "LTeamID"]].copy()
    loser_rows = loser_rows.rename(columns={"LTeamID": "TeamID"})
    loser_rows["Win"] = 0.0

    log = pd.concat([winner_rows, loser_rows], axis=0, ignore_index=True)
    log = log.sort_values(["Season", "TeamID", "DayNum"]).reset_index(drop=True)

    champions = df.sort_values(["Season", "ConfAbbrev", "DayNum"]).groupby(["Season", "ConfAbbrev"], as_index=False).tail(1)
    champ_map = {(int(r.Season), int(r.WTeamID)): 1.0 for r in champions.itertuples(index=False)}

    out = log.groupby(["Season", "TeamID"], as_index=False).agg(
        conf_tourney_games=("Win", "size"),
        conf_tourney_wins=("Win", "sum"),
        conf_tourney_last_day=("DayNum", "max"),
    )
    out["conf_tourney_losses"] = out["conf_tourney_games"] - out["conf_tourney_wins"]
    out["conf_tourney_win_pct"] = np.where(
        out["conf_tourney_games"] > 0,
        out["conf_tourney_wins"] / out["conf_tourney_games"],
        np.nan,
    )
    out["conf_tourney_rest_days"] = cutoff_day - out["conf_tourney_last_day"]
    out["conf_tourney_is_champion"] = [champ_map.get((int(s), int(t)), 0.0) for s, t in zip(out["Season"], out["TeamID"])]
    out["conf_tourney_played"] = (out["conf_tourney_games"] > 0).astype(float)
    return out[cols]
