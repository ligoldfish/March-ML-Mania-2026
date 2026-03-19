from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

from .config import RANDOM_STATE


def _winner_view_games(team_game_log: pd.DataFrame, season: int, daynum_max: int) -> pd.DataFrame:
    df = team_game_log[(team_game_log["Season"] == season) & (team_game_log["DayNum"] <= daynum_max)].copy()
    return df[df["Win"] == 1].copy()


def fit_team_rating_ridge(
    team_game_log: pd.DataFrame,
    season: int,
    daynum_max: int,
    alpha: float = 12.0,
) -> pd.DataFrame:
    """
    完整补齐：
    1) 目标改为 per-100 possession margin
    2) 显式建模 home-court intercept
    3) 同时估计 team strength / offensive rating / defensive rating 三套值
    """
    df_one = _winner_view_games(team_game_log, season, daynum_max)
    if df_one.empty:
        return pd.DataFrame(columns=[
            "Season", "TeamID",
            "team_rating_ridge", "team_off_ridge", "team_def_ridge",
            "team_net_from_od", "home_court_adv",
        ])

    teams = sorted(set(df_one["TeamID"].unique()).union(df_one["OppTeamID"].unique()))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    n = len(df_one)
    m = len(teams)
    rows = np.arange(n)
    w_idx = df_one["TeamID"].map(team_to_idx).to_numpy()
    l_idx = df_one["OppTeamID"].map(team_to_idx).to_numpy()

    poss = df_one["Poss"].replace(0, np.nan).to_numpy(dtype=float)
    margin_100 = 100.0 * df_one["Margin"].to_numpy(dtype=float) / poss
    off_w = 100.0 * df_one["Score"].to_numpy(dtype=float) / poss
    off_l = 100.0 * df_one["OppScore"].to_numpy(dtype=float) / poss

    home = (df_one["Loc"] == "H").astype(float).to_numpy()
    away = (df_one["Loc"] == "A").astype(float).to_numpy()
    home_col = home - away

    X_team = (sparse.coo_matrix((np.ones(n), (rows, w_idx)), shape=(n, m)) +
              sparse.coo_matrix((-np.ones(n), (rows, l_idx)), shape=(n, m))).tocsr()

    X_home = sparse.csr_matrix(home_col.reshape(-1, 1))
    X_margin = sparse.hstack([X_team, X_home], format="csr")

    margin_model = Ridge(alpha=alpha, fit_intercept=True, random_state=RANDOM_STATE)
    margin_model.fit(X_margin, margin_100)
    team_rating = margin_model.coef_[:m]
    home_adv = float(margin_model.coef_[m])

    # offense / defense decomposition:
    # winning team offense = off_w; losing team offense = off_l
    rows2 = np.concatenate([rows, rows])
    off_team_idx = np.concatenate([w_idx, l_idx])
    def_team_idx = np.concatenate([l_idx, w_idx])
    y_off = np.concatenate([off_w, off_l])

    X_off = sparse.coo_matrix((np.ones(2 * n), (rows2, off_team_idx)), shape=(2 * n, m)).tocsr()
    X_def = sparse.coo_matrix((np.ones(2 * n), (rows2, def_team_idx)), shape=(2 * n, m)).tocsr()
    X_od = sparse.hstack([X_off, X_def], format="csr")

    od_model = Ridge(alpha=alpha, fit_intercept=True, random_state=RANDOM_STATE)
    od_model.fit(X_od, y_off)
    off_coef = od_model.coef_[:m]
    def_coef = od_model.coef_[m:]
    net_od = off_coef - def_coef

    out = pd.DataFrame({
        "Season": season,
        "TeamID": teams,
        "team_rating_ridge": team_rating,
        "team_off_ridge": off_coef,
        "team_def_ridge": def_coef,
        "team_net_from_od": net_od,
        "home_court_adv": home_adv,
    })
    return out


def fit_conference_strength_offset(
    team_game_log: pd.DataFrame,
    team_conferences: pd.DataFrame,
    season: int,
    daynum_max: int = 60,
    alpha: float = 8.0,
) -> pd.DataFrame:
    """
    完整补齐：
    1) 只用 non-conference games
    2) 目标改为 per-100 possession margin
    3) 同时控制 team effects + conference effects + home effect
    4) 产出可直接作为 matchup offset 使用的 conf_strength
    """
    if team_conferences.empty:
        return pd.DataFrame(columns=["Season", "ConfAbbrev", "conf_strength", "conf_games"])

    conf_df = team_conferences[team_conferences["Season"] == season][["TeamID", "ConfAbbrev"]].copy()
    df = _winner_view_games(team_game_log, season, daynum_max)
    if df.empty:
        return pd.DataFrame(columns=["Season", "ConfAbbrev", "conf_strength", "conf_games"])

    df = df.merge(conf_df.rename(columns={"TeamID": "TeamID", "ConfAbbrev": "TeamConf"}), on="TeamID", how="left")
    df = df.merge(conf_df.rename(columns={"TeamID": "OppTeamID", "ConfAbbrev": "OppConf"}), on="OppTeamID", how="left")
    df = df[df["TeamConf"].notna() & df["OppConf"].notna()].copy()
    df = df[df["TeamConf"] != df["OppConf"]].copy()
    if df.empty:
        return pd.DataFrame(columns=["Season", "ConfAbbrev", "conf_strength", "conf_games"])

    teams = sorted(set(df["TeamID"].unique()).union(df["OppTeamID"].unique()))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    confs = sorted(set(df["TeamConf"].unique()).union(df["OppConf"].unique()))
    conf_to_idx = {c: i for i, c in enumerate(confs)}

    n = len(df)
    m = len(teams)
    k = len(confs)
    rows = np.arange(n)
    a_idx = df["TeamID"].map(team_to_idx).to_numpy()
    b_idx = df["OppTeamID"].map(team_to_idx).to_numpy()
    ca_idx = df["TeamConf"].map(conf_to_idx).to_numpy()
    cb_idx = df["OppConf"].map(conf_to_idx).to_numpy()

    poss = df["Poss"].replace(0, np.nan).to_numpy(dtype=float)
    y = 100.0 * df["Margin"].to_numpy(dtype=float) / poss

    X_team = (sparse.coo_matrix((np.ones(n), (rows, a_idx)), shape=(n, m)) +
              sparse.coo_matrix((-np.ones(n), (rows, b_idx)), shape=(n, m))).tocsr()
    X_conf = (sparse.coo_matrix((np.ones(n), (rows, ca_idx)), shape=(n, k)) +
              sparse.coo_matrix((-np.ones(n), (rows, cb_idx)), shape=(n, k))).tocsr()
    home = (df["Loc"] == "H").astype(float).to_numpy() - (df["Loc"] == "A").astype(float).to_numpy()
    X_home = sparse.csr_matrix(home.reshape(-1, 1))

    X = sparse.hstack([X_team, X_conf, X_home], format="csr")
    model = Ridge(alpha=alpha, fit_intercept=True, random_state=RANDOM_STATE)
    model.fit(X, y)

    conf_coef = model.coef_[m:m+k]
    counts = pd.Series(np.concatenate([df["TeamConf"].to_numpy(), df["OppConf"].to_numpy()])).value_counts().to_dict()

    out = pd.DataFrame({
        "Season": season,
        "ConfAbbrev": confs,
        "conf_strength": conf_coef,
        "conf_games": [float(counts.get(c, 0)) for c in confs],
    })
    return out
