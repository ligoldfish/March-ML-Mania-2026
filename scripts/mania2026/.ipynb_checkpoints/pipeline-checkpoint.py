from __future__ import annotations

import pandas as pd

from .io_kaggle import (
    load_gender_bundle,
    build_submission_frame,
    parse_submission_id,
)
from .data_builder import build_team_game_log_from_detailed
from .features_boxscore import (
    add_boxscore_rate_features,
    build_team_season_snapshots,
    build_conference_tourney_snapshot_features,
)
from .features_massey import build_massey_snapshot_features
from .ratings import fit_team_rating_ridge, fit_conference_strength_offset
from .features_matchup import prepare_seed_table, build_tourney_training_matchups, attach_team_features_for_matchups
from .bracket import annotate_matchups_with_bracket
from .modeling import make_symmetric_dataset
from .config import (
    ROLLING_WINDOWS,
    TARGET_SEASON,
    INFO_CUTOFF_DAY,
    USE_MASSEY_FOR_MEN,
    NONCONF_CUTOFF_DAY,
)


def _build_gender_base_artifacts(gender: str) -> dict:
    bundle = load_gender_bundle(gender)
    regular_log = build_team_game_log_from_detailed(bundle["regular_detailed"], game_type="regular")
    regular_log = regular_log[regular_log["DayNum"] <= INFO_CUTOFF_DAY].copy()
    regular_log = add_boxscore_rate_features(regular_log)

    team_snapshot = build_team_season_snapshots(regular_log, windows=ROLLING_WINDOWS, cutoff_day=INFO_CUTOFF_DAY)

    conf_tourney_snapshot = build_conference_tourney_snapshot_features(
        bundle.get("conference_tourney", pd.DataFrame()),
        cutoff_day=INFO_CUTOFF_DAY,
    )
    if not conf_tourney_snapshot.empty:
        team_snapshot = team_snapshot.merge(conf_tourney_snapshot, on=["Season", "TeamID"], how="left")
        fill_zero_cols = [
            "conf_tourney_games", "conf_tourney_wins", "conf_tourney_losses",
            "conf_tourney_is_champion", "conf_tourney_played",
        ]
        for c in fill_zero_cols:
            if c in team_snapshot.columns:
                team_snapshot[c] = team_snapshot[c].fillna(0.0)

    seasons = sorted(team_snapshot["Season"].unique())

    rating_rows, conf_rows = [], []
    for season in seasons:
        rating_rows.append(fit_team_rating_ridge(regular_log, season=season, daynum_max=INFO_CUTOFF_DAY))
        conf_rows.append(fit_conference_strength_offset(
            regular_log,
            bundle["team_conferences"],
            season=season,
            daynum_max=NONCONF_CUTOFF_DAY,
        ))

    rating_rows = [x for x in rating_rows if x is not None and not x.empty]
    conf_rows = [x for x in conf_rows if x is not None and not x.empty]
    team_ratings = pd.concat(rating_rows, axis=0, ignore_index=True) if rating_rows else pd.DataFrame(columns=["Season", "TeamID"])
    conf_strength = pd.concat(conf_rows, axis=0, ignore_index=True) if conf_rows else pd.DataFrame(columns=["Season", "ConfAbbrev"])

    if gender == "M" and USE_MASSEY_FOR_MEN and "massey" in bundle and not bundle["massey"].empty:
        team_keys = team_snapshot[["Season", "TeamID"]].drop_duplicates().copy()
        massey_snapshot = build_massey_snapshot_features(bundle["massey"], team_keys=team_keys, cutoff_day=INFO_CUTOFF_DAY)
        team_snapshot = team_snapshot.merge(massey_snapshot, on=["Season", "TeamID"], how="left")

    seeds = prepare_seed_table(bundle["seeds"])
    return {
        "bundle": bundle,
        "regular_log": regular_log,
        "team_snapshot": team_snapshot,
        "team_ratings": team_ratings,
        "conf_strength": conf_strength,
        "seeds": seeds,
    }


def _attach_all_features(art: dict, matchups: pd.DataFrame) -> pd.DataFrame:
    df = attach_team_features_for_matchups(
        matchups,
        team_features=art["team_snapshot"],
        seeds=art["seeds"],
        team_ratings=art["team_ratings"],
        team_conferences=art["bundle"]["team_conferences"],
        conf_strength=art["conf_strength"],
    )
    df = annotate_matchups_with_bracket(
        df,
        seeds_df=art["seeds"],
        slots_df=art["bundle"].get("slots", pd.DataFrame()),
    )
    return df


def prepare_gender_training_frame(gender: str) -> pd.DataFrame:
    art = _build_gender_base_artifacts(gender)
    train_matchups = build_tourney_training_matchups(art["bundle"]["tourney_compact"])
    train_df = _attach_all_features(art, train_matchups)
    train_df = make_symmetric_dataset(train_df)
    train_df["Gender"] = gender
    return train_df


def build_2026_submission_pairs(stage: int = 2) -> pd.DataFrame:
    sub = build_submission_frame(stage=stage)
    parsed = sub["ID"].apply(parse_submission_id)
    parsed_df = pd.DataFrame(parsed.tolist(), columns=["Season", "TeamA", "TeamB"])
    out = pd.concat([sub[["ID"]], parsed_df], axis=1)
    return out[out["Season"] == TARGET_SEASON].copy()


def split_submission_pairs_by_gender(stage: int = 2) -> dict[str, pd.DataFrame]:
    pairs = build_2026_submission_pairs(stage=stage)
    m_bundle = load_gender_bundle("M")
    w_bundle = load_gender_bundle("W")
    m_teams = set(m_bundle["seeds"].query("Season == @TARGET_SEASON")["TeamID"].astype(int).tolist())
    w_teams = set(w_bundle["seeds"].query("Season == @TARGET_SEASON")["TeamID"].astype(int).tolist())

    def infer_gender(row: pd.Series) -> str:
        a = int(row["TeamA"])
        b = int(row["TeamB"])
        if a in m_teams and b in m_teams:
            return "M"
        if a in w_teams and b in w_teams:
            return "W"
        return "UNK"

    pairs["Gender"] = pairs.apply(infer_gender, axis=1)
    return {
        "M": pairs[pairs["Gender"] == "M"].copy().reset_index(drop=True),
        "W": pairs[pairs["Gender"] == "W"].copy().reset_index(drop=True),
        "UNK": pairs[pairs["Gender"] == "UNK"].copy().reset_index(drop=True),
    }


def build_current_gender_prediction_frame(gender: str, pairs_df: pd.DataFrame) -> pd.DataFrame:
    art = _build_gender_base_artifacts(gender)
    pred_matchups = pairs_df[["ID", "Season", "TeamA", "TeamB"]].copy()
    pred_matchups["GameType"] = "submission"
    pred_matchups["Neutral"] = 1
    pred_df = _attach_all_features(art, pred_matchups)
    pred_df["Gender"] = gender
    return pred_df
