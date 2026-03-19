from __future__ import annotations

import pandas as pd

from .utils import seed_to_int


def prepare_seed_table(seeds_df: pd.DataFrame) -> pd.DataFrame:
    out = seeds_df.copy()
    out["SeedLabel"] = out["Seed"].astype(str)
    out["SeedInt"] = out["SeedLabel"].apply(seed_to_int)
    out["SeedRegion"] = out["SeedLabel"].str[0]
    return out[["Season", "TeamID", "SeedLabel", "SeedInt", "SeedRegion"]]


def build_tourney_training_matchups(
    tourney_compact: pd.DataFrame,
) -> pd.DataFrame:
    df = tourney_compact.copy()
    out = pd.DataFrame({
        "Season": df["Season"],
        "DayNum": df["DayNum"],
        "TeamA": df["WTeamID"],
        "TeamB": df["LTeamID"],
        "ScoreA": df["WScore"],
        "ScoreB": df["LScore"],
        "y_win": 1,
        "y_margin": df["WScore"] - df["LScore"],
        "GameType": "tourney",
        "Neutral": 1,
    })
    return out


def _rename_side_features(df: pd.DataFrame, team_col_name: str, side: str) -> pd.DataFrame:
    out = df.copy().rename(columns={"TeamID": team_col_name})
    key_cols = {"Season", team_col_name}
    rename_map = {c: f"{c}_{side}" for c in out.columns if c not in key_cols}
    return out.rename(columns=rename_map)


def attach_team_features_for_matchups(
    matchups: pd.DataFrame,
    team_features: pd.DataFrame,
    seeds: pd.DataFrame | None = None,
    team_ratings: pd.DataFrame | None = None,
    team_conferences: pd.DataFrame | None = None,
    conf_strength: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = matchups.copy()

    fa = _rename_side_features(team_features, team_col_name="TeamA", side="A")
    fb = _rename_side_features(team_features, team_col_name="TeamB", side="B")
    df = df.merge(fa, on=["Season", "TeamA"], how="left")
    df = df.merge(fb, on=["Season", "TeamB"], how="left")

    if seeds is not None and not seeds.empty:
        sa = seeds.rename(columns={"TeamID": "TeamA", "SeedInt": "SeedA", "SeedLabel": "SeedLabelA", "SeedRegion": "SeedRegionA"})
        sb = seeds.rename(columns={"TeamID": "TeamB", "SeedInt": "SeedB", "SeedLabel": "SeedLabelB", "SeedRegion": "SeedRegionB"})
        df = df.merge(sa[["Season", "TeamA", "SeedA", "SeedLabelA", "SeedRegionA"]], on=["Season", "TeamA"], how="left")
        df = df.merge(sb[["Season", "TeamB", "SeedB", "SeedLabelB", "SeedRegionB"]], on=["Season", "TeamB"], how="left")
        df["seed_diff"] = df["SeedA"] - df["SeedB"]
        df["seed_sum"] = df["SeedA"] + df["SeedB"]
        df["seed_prod"] = df["SeedA"] * df["SeedB"]
        df["seed_abs_diff"] = (df["SeedA"] - df["SeedB"]).abs()

    if team_ratings is not None and not team_ratings.empty:
        ra = team_ratings.rename(columns={"TeamID": "TeamA"})
        rb = team_ratings.rename(columns={"TeamID": "TeamB"})
        ra = ra.rename(columns={c: f"{c}_A" for c in ra.columns if c not in {"Season", "TeamA"}})
        rb = rb.rename(columns={c: f"{c}_B" for c in rb.columns if c not in {"Season", "TeamB"}})
        df = df.merge(ra, on=["Season", "TeamA"], how="left")
        df = df.merge(rb, on=["Season", "TeamB"], how="left")

    if team_conferences is not None and not team_conferences.empty:
        ca = team_conferences.rename(columns={"TeamID": "TeamA", "ConfAbbrev": "ConfA"})
        cb = team_conferences.rename(columns={"TeamID": "TeamB", "ConfAbbrev": "ConfB"})
        df = df.merge(ca[["Season", "TeamA", "ConfA"]], on=["Season", "TeamA"], how="left")
        df = df.merge(cb[["Season", "TeamB", "ConfB"]], on=["Season", "TeamB"], how="left")
        df["same_conf"] = (df["ConfA"] == df["ConfB"]).astype(float)

    if conf_strength is not None and not conf_strength.empty and team_conferences is not None and not team_conferences.empty:
        csa = conf_strength.rename(columns={"ConfAbbrev": "ConfA", "conf_strength": "conf_strength_A", "conf_games": "conf_games_A"})
        csb = conf_strength.rename(columns={"ConfAbbrev": "ConfB", "conf_strength": "conf_strength_B", "conf_games": "conf_games_B"})
        df = df.merge(csa[["Season", "ConfA", "conf_strength_A", "conf_games_A"]], on=["Season", "ConfA"], how="left")
        df = df.merge(csb[["Season", "ConfB", "conf_strength_B", "conf_games_B"]], on=["Season", "ConfB"], how="left")

    cols_a = [c for c in df.columns if c.endswith("_A")]
    for col_a in cols_a:
        col_b = col_a[:-2] + "_B"
        if col_b in df.columns and pd.api.types.is_numeric_dtype(df[col_a]) and pd.api.types.is_numeric_dtype(df[col_b]):
            base = col_a[:-2]
            df[f"{base}_diff"] = df[col_a] - df[col_b]
            df[f"{base}_sum"] = df[col_a] + df[col_b]
            df[f"{base}_abs_diff"] = (df[col_a] - df[col_b]).abs()

    if "team_rating_ridge_diff" in df.columns and "conf_strength_diff" in df.columns:
        df["base_margin_offset"] = df["team_rating_ridge_diff"].fillna(0.0) + df["conf_strength_diff"].fillna(0.0)
    elif "team_rating_ridge_diff" in df.columns:
        df["base_margin_offset"] = df["team_rating_ridge_diff"].fillna(0.0)
    else:
        df["base_margin_offset"] = 0.0

    if "SeedA" in df.columns and "SeedB" in df.columns:
        seed_prior = -0.80 * (df["SeedA"].fillna(8.5) - df["SeedB"].fillna(8.5))
        df["base_margin_offset"] = df["base_margin_offset"] + seed_prior

    return df
