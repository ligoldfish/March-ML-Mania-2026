from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import ensure_columns


DETAILED_REQUIRED = [
    "Season", "DayNum", "WTeamID", "LTeamID",
    "WScore", "LScore", "WLoc", "NumOT",
    "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA",
    "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF",
    "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA",
    "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
]


def estimate_possessions(fga: float, fta: float, orb: float, tov: float) -> float:
    """
    常见 possessions 近似公式
    """
    return fga - orb + tov + 0.475 * fta


def build_team_game_log_from_detailed(
    detailed_df: pd.DataFrame,
    game_type: str,
) -> pd.DataFrame:
    """
    将官方 detailed results 拆成 team-game 粒度，两行一场比赛：
    一行是赢家视角，一行是输家视角
    """
    ensure_columns(detailed_df, DETAILED_REQUIRED)

    rows = []

    for _, r in detailed_df.iterrows():
        season = int(r["Season"])
        day = int(r["DayNum"])
        wteam = int(r["WTeamID"])
        lteam = int(r["LTeamID"])
        wscore = float(r["WScore"])
        lscore = float(r["LScore"])
        wloc = r["WLoc"]

        # winner row
        w_poss = estimate_possessions(r["WFGA"], r["WFTA"], r["WOR"], r["WTO"])
        l_poss = estimate_possessions(r["LFGA"], r["LFTA"], r["LOR"], r["LTO"])
        poss = 0.5 * (w_poss + l_poss)

        rows.append({
            "Season": season,
            "DayNum": day,
            "TeamID": wteam,
            "OppTeamID": lteam,
            "Score": wscore,
            "OppScore": lscore,
            "Win": 1,
            "Margin": wscore - lscore,
            "Loc": wloc,
            "Neutral": 1 if wloc == "N" else 0,
            "GameType": game_type,
            "FGM": r["WFGM"], "FGA": r["WFGA"],
            "FGM3": r["WFGM3"], "FGA3": r["WFGA3"],
            "FTM": r["WFTM"], "FTA": r["WFTA"],
            "OR": r["WOR"], "DR": r["WDR"],
            "Ast": r["WAst"], "TO": r["WTO"],
            "Stl": r["WStl"], "Blk": r["WBlk"], "PF": r["WPF"],
            "OppFGM": r["LFGM"], "OppFGA": r["LFGA"],
            "OppFGM3": r["LFGM3"], "OppFGA3": r["LFGA3"],
            "OppFTM": r["LFTM"], "OppFTA": r["LFTA"],
            "OppOR": r["LOR"], "OppDR": r["LDR"],
            "OppAst": r["LAst"], "OppTO": r["LTO"],
            "OppStl": r["LStl"], "OppBlk": r["LBlk"], "OppPF": r["LPF"],
            "Poss": poss,
        })

        # loser row
        # loser视角主客场要翻转
        if wloc == "H":
            lloc = "A"
        elif wloc == "A":
            lloc = "H"
        else:
            lloc = "N"

        rows.append({
            "Season": season,
            "DayNum": day,
            "TeamID": lteam,
            "OppTeamID": wteam,
            "Score": lscore,
            "OppScore": wscore,
            "Win": 0,
            "Margin": lscore - wscore,
            "Loc": lloc,
            "Neutral": 1 if lloc == "N" else 0,
            "GameType": game_type,
            "FGM": r["LFGM"], "FGA": r["LFGA"],
            "FGM3": r["LFGM3"], "FGA3": r["LFGA3"],
            "FTM": r["LFTM"], "FTA": r["LFTA"],
            "OR": r["LOR"], "DR": r["LDR"],
            "Ast": r["LAst"], "TO": r["LTO"],
            "Stl": r["LStl"], "Blk": r["LBlk"], "PF": r["LPF"],
            "OppFGM": r["WFGM"], "OppFGA": r["WFGA"],
            "OppFGM3": r["WFGM3"], "OppFGA3": r["WFGA3"],
            "OppFTM": r["WFTM"], "OppFTA": r["WFTA"],
            "OppOR": r["WOR"], "OppDR": r["WDR"],
            "OppAst": r["WAst"], "OppTO": r["WTO"],
            "OppStl": r["WStl"], "OppBlk": r["WBlk"], "OppPF": r["WPF"],
            "Poss": poss,
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["Season", "DayNum", "TeamID"]).reset_index(drop=True)
    return out


def build_full_team_game_log(
    regular_detailed: pd.DataFrame,
    tourney_detailed: pd.DataFrame,
) -> pd.DataFrame:
    reg = build_team_game_log_from_detailed(regular_detailed, game_type="regular")
    tour = build_team_game_log_from_detailed(tourney_detailed, game_type="tourney")
    return pd.concat([reg, tour], axis=0, ignore_index=True)