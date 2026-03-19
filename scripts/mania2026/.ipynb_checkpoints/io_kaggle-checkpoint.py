from __future__ import annotations

from pathlib import Path
import pandas as pd

from .config import DATA_DIR


def load_csv(name: str, data_dir: Path | None = None) -> pd.DataFrame:
    """
    读取 Kaggle 官方 csv.
    name 不带 .csv
    """
    base = data_dir or DATA_DIR
    path = base / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path)


def load_gender_bundle(gender: str) -> dict[str, pd.DataFrame]:
    """
    gender: 'M' 或 'W'
    """
    if gender not in {"M", "W"}:
        raise ValueError("gender must be 'M' or 'W'")

    bundle = {
        "teams": load_csv(f"{gender}Teams"),
        "team_conferences": load_csv(f"{gender}TeamConferences"),
        "regular_compact": load_csv(f"{gender}RegularSeasonCompactResults"),
        "regular_detailed": load_csv(f"{gender}RegularSeasonDetailedResults"),
        "tourney_compact": load_csv(f"{gender}NCAATourneyCompactResults"),
        "tourney_detailed": load_csv(f"{gender}NCAATourneyDetailedResults"),
        "conference_tourney": load_csv(f"{gender}ConferenceTourneyGames"),
        "seeds": load_csv(f"{gender}NCAATourneySeeds"),
    }

    try:
        bundle["slots"] = load_csv(f"{gender}NCAATourneySlots")
    except FileNotFoundError:
        bundle["slots"] = pd.DataFrame()

    if gender == "M":
        try:
            bundle["massey"] = load_csv("MMasseyOrdinals")
        except FileNotFoundError:
            bundle["massey"] = pd.DataFrame()
        try:
            bundle["seed_round_slots"] = load_csv("MNCAATourneySeedRoundSlots")
        except FileNotFoundError:
            bundle["seed_round_slots"] = pd.DataFrame()

    return bundle


def parse_submission_id(id_str: str) -> tuple[int, int, int]:
    """
    Kaggle 提交 ID 通常形如: Season_Team1_Team2
    """
    season, team1, team2 = id_str.split("_")
    return int(season), int(team1), int(team2)


def build_submission_frame(stage: int = 2) -> pd.DataFrame:
    name = f"SampleSubmissionStage{stage}"
    df = load_csv(name)
    if "Pred" not in df.columns:
        pred_cols = [c for c in df.columns if c.lower() != "id"]
        if len(pred_cols) != 1:
            raise ValueError(f"Unexpected submission columns: {df.columns.tolist()}")
        df = df.rename(columns={pred_cols[0]: "Pred"})
    return df
