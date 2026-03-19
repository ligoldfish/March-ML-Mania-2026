from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

from .utils import brier_score, clip_probs, shrink_probs
from .modeling import (
    fit_margin_model,
    fit_prob_model,
    predict_margin,
    select_feature_columns,
    get_usable_feature_columns,
    tune_margin_params,
    tune_prob_params,
    make_expanding_oof_margin_predictions,
)
from .calibration import MarginToProbCalibrator
from .bracket import (
    build_bracket_prior_model,
    predict_bracket_prior,
    apply_p6_bracket_postprocess,
)
from .config import SHRINK_GRID, PROB_CLIP_GRID, ENSEMBLE_WEIGHT_GRID, P6_ALPHA_GRID, P6_DECAY_GRID


@dataclass
class CVFoldResult:
    season: int
    n_train: int
    n_valid: int
    brier_margin_calibrated: float
    brier_prob_direct: float
    brier_bracket_prior: float
    margin_params: str
    prob_params: str
    calibrator_fit_rows: int


BRACKET_KEEP_COLS = [
    "SeedA", "SeedB", "SeedLabelA", "SeedLabelB", "SeedRegionA", "SeedRegionB",
    "same_region", "cross_region", "same_conf",
    "bracket_meeting_possible", "bracket_lca_slot", "bracket_earliest_round", "bracket_path_len_sum",
    "bracket_round_is_playin", "bracket_round_is_r1", "bracket_round_is_r2", "bracket_round_is_r3",
    "bracket_round_is_r4", "bracket_round_is_r5", "bracket_round_is_r6",
    "seed_diff", "seed_abs_diff", "seed_sum", "seed_diff_x_round", "seed_abs_diff_x_round",
]

def _fit_oof_margin_calibrator(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    margin_params: dict,
) -> tuple[MarginToProbCalibrator, pd.Series]:
    oof_margin = make_expanding_oof_margin_predictions(train_df, feature_cols, params=margin_params)
    mask = oof_margin.notna()

    if int(mask.sum()) < 200 or train_df.loc[mask, "y_win"].nunique() < 2:
        full_model = fit_margin_model(train_df, feature_cols, params=margin_params)
        oof_margin = pd.Series(
            predict_margin(full_model, train_df, feature_cols),
            index=train_df.index,
            dtype=float,
        )
        mask = oof_margin.notna()

    calibrator = MarginToProbCalibrator().fit(
        oof_margin.loc[mask].to_numpy(),
        train_df.loc[mask, "y_win"].to_numpy(),
    )
    return calibrator, oof_margin


def season_group_cv(df: pd.DataFrame, valid_seasons: list[int]) -> tuple[list[CVFoldResult], pd.DataFrame]:
    results: list[CVFoldResult] = []
    oof_rows = []
    feature_cols = select_feature_columns(df)

    for val_season in valid_seasons:
        tr = df[df["Season"] < val_season].copy()
        va = df[df["Season"] == val_season].copy()
        if tr.empty or va.empty:
            continue

        usable_feature_cols = get_usable_feature_columns(tr, feature_cols)
        if not usable_feature_cols:
            continue

        margin_params = tune_margin_params(tr, usable_feature_cols)
        prob_params = tune_prob_params(tr, usable_feature_cols)

        margin_model = fit_margin_model(tr, usable_feature_cols, params=margin_params)
        calibrator, m_hat_tr_oof = _fit_oof_margin_calibrator(tr, usable_feature_cols, margin_params)
        m_hat_va = predict_margin(margin_model, va, usable_feature_cols)
        p_margin_va = calibrator.predict_proba(m_hat_va)

        prob_model = fit_prob_model(tr, usable_feature_cols, params=prob_params)
        p_prob_va = prob_model.predict_proba(va[usable_feature_cols])[:, 1]

        bracket_model = build_bracket_prior_model(tr)
        p_bracket_va = predict_bracket_prior(bracket_model, va)

        y_true = va["y_win"].to_numpy(dtype=float)
        row = CVFoldResult(
            season=val_season,
            n_train=len(tr),
            n_valid=len(va),
            brier_margin_calibrated=brier_score(y_true, p_margin_va),
            brier_prob_direct=brier_score(y_true, p_prob_va),
            brier_bracket_prior=brier_score(y_true, p_bracket_va),
            margin_params=str(margin_params),
            prob_params=str(prob_params),
            calibrator_fit_rows=int(m_hat_tr_oof.notna().sum()),
        )
        results.append(row)

        keep_cols = [c for c in BRACKET_KEEP_COLS if c in va.columns]
        fold_oof = va[["Season", "TeamA", "TeamB", "y_win", "y_margin"] + keep_cols].copy()
        fold_oof["p_margin_calibrated"] = p_margin_va
        fold_oof["p_prob_direct"] = p_prob_va
        fold_oof["p_bracket_prior"] = p_bracket_va
        oof_rows.append(fold_oof)

    oof_df = pd.concat(oof_rows, axis=0, ignore_index=True) if oof_rows else pd.DataFrame()
    return results, oof_df

def make_ensemble_probs(
    p_margin: np.ndarray,
    p_prob: np.ndarray,
    weight_margin: float,
    shrink_k: float,
    prob_clip: tuple[float, float],
) -> np.ndarray:
    p = weight_margin * p_margin + (1.0 - weight_margin) * p_prob
    p = shrink_probs(p, shrink_k)
    p = clip_probs(p, *prob_clip)
    return p


def apply_full_postprocess(
    oof_df: pd.DataFrame,
    weight_margin: float,
    shrink_k: float,
    prob_clip: tuple[float, float],
    p6_alpha: float,
    p6_decay: float,
) -> np.ndarray:
    p_base = make_ensemble_probs(
        p_margin=oof_df["p_margin_calibrated"].to_numpy(dtype=float),
        p_prob=oof_df["p_prob_direct"].to_numpy(dtype=float),
        weight_margin=weight_margin,
        shrink_k=shrink_k,
        prob_clip=prob_clip,
    )
    p_bracket = oof_df.get("p_bracket_prior", pd.Series(np.full(len(oof_df), 0.5))).to_numpy(dtype=float)
    rounds = oof_df.get("bracket_earliest_round", pd.Series(np.full(len(oof_df), np.nan))).to_numpy(dtype=float)
    feasible = oof_df.get("bracket_meeting_possible", pd.Series(np.zeros(len(oof_df)))).to_numpy(dtype=float)
    p = apply_p6_bracket_postprocess(
        p_base=p_base,
        p_bracket=p_bracket,
        rounds=rounds,
        feasible=feasible,
        base_alpha=p6_alpha,
        decay=p6_decay,
    )
    p = clip_probs(p, *prob_clip)
    return p


def search_best_postprocess(oof_df: pd.DataFrame) -> dict[str, float]:
    if oof_df.empty:
        return {
            "weight_margin": 0.5,
            "weight_prob": 0.5,
            "best_brier": np.nan,
            "shrink_k": 1.0,
            "clip_low": 0.03,
            "clip_high": 0.97,
            "p6_alpha": 0.0,
            "p6_decay": 1.0,
        }

    y_true = oof_df["y_win"].to_numpy(dtype=float)
    best = None
    best_score = None
    for w_margin in ENSEMBLE_WEIGHT_GRID:
        for shrink_k in SHRINK_GRID:
            for prob_clip in PROB_CLIP_GRID:
                for p6_alpha in P6_ALPHA_GRID:
                    for p6_decay in P6_DECAY_GRID:
                        p = apply_full_postprocess(oof_df, w_margin, shrink_k, prob_clip, p6_alpha, p6_decay)
                        score = brier_score(y_true, p)
                        if best_score is None or score < best_score:
                            best_score = score
                            best = {
                                "weight_margin": float(w_margin),
                                "weight_prob": float(1.0 - w_margin),
                                "best_brier": float(score),
                                "shrink_k": float(shrink_k),
                                "clip_low": float(prob_clip[0]),
                                "clip_high": float(prob_clip[1]),
                                "p6_alpha": float(p6_alpha),
                                "p6_decay": float(p6_decay),
                            }
    return best


def per_season_ensemble_scores(oof_df: pd.DataFrame, cfg: dict[str, float]) -> pd.DataFrame:
    if oof_df.empty:
        return pd.DataFrame(columns=["Season", "brier_best_ensemble"])
    p = apply_full_postprocess(
        oof_df,
        weight_margin=cfg["weight_margin"],
        shrink_k=cfg["shrink_k"],
        prob_clip=(cfg["clip_low"], cfg["clip_high"]),
        p6_alpha=cfg.get("p6_alpha", 0.0),
        p6_decay=cfg.get("p6_decay", 1.0),
    )
    tmp = oof_df[["Season", "y_win"]].copy()
    tmp["p_best_ensemble"] = p
    rows = []
    for season, g in tmp.groupby("Season"):
        rows.append({
            "Season": int(season),
            "brier_best_ensemble": brier_score(g["y_win"].to_numpy(dtype=float), g["p_best_ensemble"].to_numpy(dtype=float)),
        })
    return pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)