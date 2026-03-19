from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.feature_selection import VarianceThreshold

from .config import RANDOM_STATE, MARGIN_MODEL_GRID, PROB_MODEL_GRID, INNER_CV_MIN_SEASONS
from .utils import brier_score


OFFSET_COL = "base_margin_offset"
IGNORE_FEATURE_COLS = {
    "Season", "DayNum", "TeamA", "TeamB", "ScoreA", "ScoreB",
    "y_win", "y_margin", "GameType", "Gender", "ID",
    "SeedLabelA", "SeedLabelB", "SeedRegionA", "SeedRegionB",
    "ConfA", "ConfB", "bracket_lca_slot",
}
EXPLICIT_KEEP_COLS = {
    OFFSET_COL,
    "seed_diff", "seed_abs_diff", "seed_sum", "seed_diff_x_round", "seed_abs_diff_x_round",
    "same_conf", "same_region", "cross_region",
    "bracket_meeting_possible", "bracket_earliest_round", "bracket_path_len_sum",
    "bracket_round_is_playin", "bracket_round_is_r1", "bracket_round_is_r2", "bracket_round_is_r3",
    "bracket_round_is_r4", "bracket_round_is_r5", "bracket_round_is_r6",
}
CORE_DIFF_KEYWORDS = (
    "team_rating_ridge", "team_net_from_od", "team_off_ridge", "team_def_ridge",
    "conf_strength", "conf_games", "massey", "ordinal", "games_played", "rest_days",
    "n_games__", "Win__", "Margin__", "Score__", "OppScore__", "Poss__",
    "eFG", "TS", "TOV_rate", "ORB_rate", "DRB_rate", "FTR", "FG3_share",
    "off_rating", "def_rating", "net_rating", "home_flag", "away_flag", "neutral_flag",
    "last_day_played", "conf_tourney",
)


def _is_candidate_feature(col: str) -> bool:
    if col in IGNORE_FEATURE_COLS:
        return False
    if col in EXPLICIT_KEEP_COLS:
        return True
    if col.endswith("_A") or col.endswith("_B"):
        return False
    if col.endswith("_diff") or col.endswith("_abs_diff"):
        return any(k in col for k in CORE_DIFF_KEYWORDS)
    if col.endswith("_sum"):
        return any(k in col for k in ("seed", "games_played", "conf_games", "conf_tourney_games", "n_games__season", "Poss__season"))
    return False


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and _is_candidate_feature(c)
    ]
    cols = sorted(set(cols), key=cols.index)
    return cols


def get_usable_feature_columns(train_df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    usable_cols: list[str] = []
    for col in feature_cols:
        if col not in train_df.columns:
            continue
        s = train_df[col]
        if s.notna().sum() == 0:
            continue
        if s.nunique(dropna=True) <= 1:
            continue
        usable_cols.append(col)
    return usable_cols


def build_margin_model(alpha: float = 0.05, l1_ratio: float = 0.05) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("var", VarianceThreshold(threshold=1e-6)),
        ("model", ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            random_state=RANDOM_STATE,
            max_iter=200000,
            tol=1e-3,
            selection="random",
        )),
    ])


def build_prob_model(C: float = 1.0, l1_ratio: float = 0.1) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=l1_ratio, C=C,
            random_state=RANDOM_STATE, max_iter=10000,
        )),
    ])


def _fit_margin_with_offset(train_df: pd.DataFrame, feature_cols: list[str], alpha: float, l1_ratio: float) -> Pipeline:
    X = train_df[feature_cols]
    y = train_df["y_margin"].to_numpy(dtype=float)
    if OFFSET_COL in train_df.columns:
        y = y - train_df[OFFSET_COL].fillna(0.0).to_numpy(dtype=float)
    model = build_margin_model(alpha=alpha, l1_ratio=l1_ratio)
    model.fit(X, y)
    return model


def predict_margin(model: Pipeline, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    X = df[feature_cols]
    pred = model.predict(X)
    if OFFSET_COL in df.columns:
        pred = pred + df[OFFSET_COL].fillna(0.0).to_numpy(dtype=float)
    return pred


def fit_margin_model(train_df: pd.DataFrame, feature_cols: list[str], params: dict | None = None) -> Pipeline:
    params = params or MARGIN_MODEL_GRID[2]
    return _fit_margin_with_offset(train_df, feature_cols, alpha=params["alpha"], l1_ratio=params["l1_ratio"])


def fit_prob_model(train_df: pd.DataFrame, feature_cols: list[str], params: dict | None = None) -> Pipeline:
    params = params or PROB_MODEL_GRID[2]
    X = train_df[feature_cols]
    y = train_df["y_win"].to_numpy(dtype=int)
    model = build_prob_model(C=params["C"], l1_ratio=params["l1_ratio"])
    model.fit(X, y)
    return model


def _inner_valid_seasons(train_df: pd.DataFrame) -> list[int]:
    seasons = sorted(train_df["Season"].unique())
    if len(seasons) <= INNER_CV_MIN_SEASONS:
        return seasons[-2:-1] if len(seasons) >= 2 else []
    return seasons[-min(4, len(seasons)-1):]

OFFSET_COL = "base_margin_offset"


def _swap_ab_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    explicit_pairs = [
        ("TeamA", "TeamB"),
        ("ScoreA", "ScoreB"),
        ("SeedA", "SeedB"),
        ("SeedLabelA", "SeedLabelB"),
        ("SeedRegionA", "SeedRegionB"),
        ("ConfA", "ConfB"),
    ]

    for a, b in explicit_pairs:
        if a in out.columns and b in out.columns:
            tmp = out[a].copy()
            out[a] = out[b].to_numpy()
            out[b] = tmp.to_numpy()

    seen = set()
    for col in list(out.columns):
        if col in seen:
            continue
        if col.endswith("_A"):
            other = col[:-2] + "_B"
            if other in out.columns:
                tmp = out[col].copy()
                out[col] = out[other].to_numpy()
                out[other] = tmp.to_numpy()
                seen.add(col)
                seen.add(other)

    return out


def _is_signed_directional_feature(col: str) -> bool:
    if col == OFFSET_COL:
        return True
    if "_abs_diff" in col:
        return False
    if col.endswith("_diff"):
        return True
    if "_diff_" in col:
        return True
    return False


def make_symmetric_dataset(df: pd.DataFrame) -> pd.DataFrame:
    a = df.copy()
    b = _swap_ab_columns(df)

    if "y_win" in b.columns:
        b["y_win"] = 1 - b["y_win"]
    if "y_margin" in b.columns:
        b["y_margin"] = -b["y_margin"]

    for c in b.columns.tolist():
        if _is_signed_directional_feature(c):
            b[c] = -b[c]

    return pd.concat([a, b], axis=0, ignore_index=True)


def get_usable_feature_columns(train_df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    usable_cols = []
    for col in feature_cols:
        if col not in train_df.columns:
            continue
        s = train_df[col]
        if s.notna().sum() == 0:
            continue
        if s.nunique(dropna=True) <= 1:
            continue
        usable_cols.append(col)
    return usable_cols


def make_expanding_oof_margin_predictions(
    df: pd.DataFrame,
    feature_cols: list[str],
    params: dict | None = None,
) -> pd.Series:
    params = params or MARGIN_MODEL_GRID[2]
    out = pd.Series(np.nan, index=df.index, dtype=float)
    seasons = sorted(df["Season"].unique())

    for season in seasons:
        train_mask = df["Season"] < season
        valid_mask = df["Season"] == season
        if not train_mask.any() or not valid_mask.any():
            continue

        tr = df.loc[train_mask].copy()
        va = df.loc[valid_mask].copy()

        usable_feature_cols = get_usable_feature_columns(tr, feature_cols)
        if not usable_feature_cols:
            continue

        model = fit_margin_model(tr, usable_feature_cols, params=params)
        out.loc[va.index] = predict_margin(model, va, usable_feature_cols)

    return out


def tune_margin_params(train_df: pd.DataFrame, feature_cols: list[str]) -> dict:
    valid_seasons = _inner_valid_seasons(train_df)
    if not valid_seasons:
        return MARGIN_MODEL_GRID[2]

    best = None
    best_score = None

    for params in MARGIN_MODEL_GRID:
        fold_scores = []
        for val_season in valid_seasons:
            tr = train_df[train_df["Season"] < val_season].copy()
            va = train_df[train_df["Season"] == val_season].copy()
            if tr.empty or va.empty:
                continue

            usable_feature_cols = get_usable_feature_columns(tr, feature_cols)
            if not usable_feature_cols:
                continue

            model = _fit_margin_with_offset(
                tr,
                usable_feature_cols,
                alpha=params["alpha"],
                l1_ratio=params["l1_ratio"],
            )
            pred = predict_margin(model, va, usable_feature_cols)
            fold_scores.append(float(np.mean((va["y_margin"].to_numpy(dtype=float) - pred) ** 2)))

        if not fold_scores:
            continue

        score = float(np.mean(fold_scores))
        if best_score is None or score < best_score:
            best_score = score
            best = params

    return best or MARGIN_MODEL_GRID[2]


def tune_prob_params(train_df: pd.DataFrame, feature_cols: list[str]) -> dict:
    valid_seasons = _inner_valid_seasons(train_df)
    if not valid_seasons:
        return PROB_MODEL_GRID[2]

    best = None
    best_score = None

    for params in PROB_MODEL_GRID:
        fold_scores = []
        for val_season in valid_seasons:
            tr = train_df[train_df["Season"] < val_season].copy()
            va = train_df[train_df["Season"] == val_season].copy()
            if tr.empty or va.empty:
                continue

            usable_feature_cols = get_usable_feature_columns(tr, feature_cols)
            if not usable_feature_cols:
                continue

            model = fit_prob_model(tr, usable_feature_cols, params=params)
            pred = model.predict_proba(va[usable_feature_cols])[:, 1]
            fold_scores.append(brier_score(va["y_win"].to_numpy(dtype=float), pred))

        if not fold_scores:
            continue

        score = float(np.mean(fold_scores))
        if best_score is None or score < best_score:
            best_score = score
            best = params

    return best or PROB_MODEL_GRID[2]