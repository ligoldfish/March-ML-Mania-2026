from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


BRACKET_PRIOR_FEATURES = [
    "SeedA",
    "SeedB",
    "seed_diff",
    "seed_abs_diff",
    "seed_sum",
    "same_region",
    "cross_region",
    "same_conf",
    "bracket_earliest_round",
    "bracket_round_is_playin",
    "bracket_round_is_r1",
    "bracket_round_is_r2",
    "bracket_round_is_r3",
    "bracket_round_is_r4",
    "bracket_round_is_r5",
    "bracket_round_is_r6",
    "bracket_path_len_sum",
    "seed_diff_x_round",
    "seed_abs_diff_x_round",
]


def _parse_seed_region(seed_label: str | float | None) -> str | None:
    if seed_label is None or (isinstance(seed_label, float) and np.isnan(seed_label)):
        return None
    s = str(seed_label)
    return s[0] if s and s[0].isalpha() else None


_seed_num_pat = re.compile(r"(\d{1,2})")


def _parse_seed_num(seed_label: str | float | None) -> float:
    if seed_label is None or (isinstance(seed_label, float) and np.isnan(seed_label)):
        return np.nan
    m = _seed_num_pat.search(str(seed_label))
    return float(int(m.group(1))) if m else np.nan


_round_pat = re.compile(r"^R(\d)")
_playin_pat = re.compile(r"^[A-Z](\d{2})$")


def _explicit_slot_round(slot: str) -> int | None:
    m = _round_pat.match(slot)
    if m:
        return int(m.group(1))
    # play-in slot names like W16, Y11 ...
    if _playin_pat.match(slot):
        return 0
    return None


class SlotBracket:
    def __init__(self, slots_season: pd.DataFrame) -> None:
        self.slots = slots_season.copy()
        self.children: dict[str, tuple[str, str]] = {
            str(r["Slot"]): (str(r["StrongSeed"]), str(r["WeakSeed"]))
            for _, r in self.slots.iterrows()
        }
        self.parents: dict[str, str] = {}
        for slot, (s, w) in self.children.items():
            self.parents[s] = slot
            self.parents[w] = slot

        self.roots = [slot for slot in self.children if slot not in self.parents]
        if not self.roots and self.children:
            # fallback: highest round slots as roots
            rounds = {slot: self.slot_round(slot) for slot in self.children}
            max_round = max(rounds.values()) if rounds else 0
            self.roots = [k for k, v in rounds.items() if v == max_round]

        self.seed_paths = self._build_seed_paths()

    @lru_cache(maxsize=None)
    def slot_round(self, node: str) -> int:
        if node not in self.children:
            return 0
        exp = _explicit_slot_round(node)
        if exp is not None:
            return exp
        s, w = self.children[node]
        return 1 + max(self.slot_round(s), self.slot_round(w))

    def _build_seed_paths(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}

        def dfs(node: str, path: list[str]) -> None:
            if node not in self.children:
                out[node] = path[:]
                return
            new_path = path + [node]
            s, w = self.children[node]
            dfs(s, new_path)
            dfs(w, new_path)

        for root in self.roots:
            dfs(root, [])
        return out

    def pair_info(self, seed_a: str | None, seed_b: str | None) -> dict[str, Any]:
        if seed_a is None or seed_b is None:
            return {
                "SeedLabelA": seed_a,
                "SeedLabelB": seed_b,
                "SeedRegionA": _parse_seed_region(seed_a),
                "SeedRegionB": _parse_seed_region(seed_b),
                "same_region": np.nan,
                "cross_region": np.nan,
                "bracket_meeting_possible": 0.0,
                "bracket_lca_slot": None,
                "bracket_earliest_round": np.nan,
                "bracket_path_len_sum": np.nan,
            }

        path_a = self.seed_paths.get(seed_a)
        path_b = self.seed_paths.get(seed_b)
        region_a = _parse_seed_region(seed_a)
        region_b = _parse_seed_region(seed_b)

        if path_a is None or path_b is None:
            return {
                "SeedLabelA": seed_a,
                "SeedLabelB": seed_b,
                "SeedRegionA": region_a,
                "SeedRegionB": region_b,
                "same_region": float(region_a == region_b) if region_a and region_b else np.nan,
                "cross_region": float(region_a != region_b) if region_a and region_b else np.nan,
                "bracket_meeting_possible": 0.0,
                "bracket_lca_slot": None,
                "bracket_earliest_round": np.nan,
                "bracket_path_len_sum": np.nan,
            }

        lca = None
        common_len = 0
        for a, b in zip(path_a, path_b):
            if a == b:
                lca = a
                common_len += 1
            else:
                break

        same_region = float(region_a == region_b) if region_a and region_b else np.nan
        cross_region = float(region_a != region_b) if region_a and region_b else np.nan
        if lca is None:
            return {
                "SeedLabelA": seed_a,
                "SeedLabelB": seed_b,
                "SeedRegionA": region_a,
                "SeedRegionB": region_b,
                "same_region": same_region,
                "cross_region": cross_region,
                "bracket_meeting_possible": 0.0,
                "bracket_lca_slot": None,
                "bracket_earliest_round": np.nan,
                "bracket_path_len_sum": np.nan,
            }

        path_len_sum = (len(path_a) - common_len) + (len(path_b) - common_len)
        return {
            "SeedLabelA": seed_a,
            "SeedLabelB": seed_b,
            "SeedRegionA": region_a,
            "SeedRegionB": region_b,
            "same_region": same_region,
            "cross_region": cross_region,
            "bracket_meeting_possible": 1.0,
            "bracket_lca_slot": lca,
            "bracket_earliest_round": float(self.slot_round(lca)),
            "bracket_path_len_sum": float(path_len_sum),
        }



def build_slot_brackets(slots_df: pd.DataFrame) -> dict[int, SlotBracket]:
    out: dict[int, SlotBracket] = {}
    if slots_df is None or slots_df.empty:
        return out
    for season, g in slots_df.groupby("Season"):
        out[int(season)] = SlotBracket(g)
    return out


def annotate_matchups_with_bracket(
    matchups: pd.DataFrame,
    seeds_df: pd.DataFrame,
    slots_df: pd.DataFrame,
) -> pd.DataFrame:
    df = matchups.copy()

    if seeds_df is None or seeds_df.empty or slots_df is None or slots_df.empty:
        return _add_empty_bracket_cols(df)

    seeds = seeds_df.copy()
    if "SeedLabel" not in seeds.columns:
        seeds["SeedLabel"] = seeds["Seed"].astype(str)
    if "SeedInt" not in seeds.columns:
        seeds["SeedInt"] = seeds["SeedLabel"].apply(_parse_seed_num)
    if "SeedRegion" not in seeds.columns:
        seeds["SeedRegion"] = seeds["SeedLabel"].apply(_parse_seed_region)

    # ===== 1) 只在缺失时才 merge seed 信息 =====
    need_cols_a = ["SeedLabelA", "SeedA", "SeedRegionA"]
    need_cols_b = ["SeedLabelB", "SeedB", "SeedRegionB"]

    missing_a = [c for c in need_cols_a if c not in df.columns]
    missing_b = [c for c in need_cols_b if c not in df.columns]

    if missing_a:
        sa = seeds.rename(columns={
            "TeamID": "TeamA",
            "SeedLabel": "SeedLabelA",
            "SeedInt": "SeedA",
            "SeedRegion": "SeedRegionA",
        })
        keep_a = [c for c in ["Season", "TeamA", "SeedLabelA", "SeedA", "SeedRegionA"] if c in sa.columns]
        df = df.merge(sa[keep_a], on=["Season", "TeamA"], how="left")

    if missing_b:
        sb = seeds.rename(columns={
            "TeamID": "TeamB",
            "SeedLabel": "SeedLabelB",
            "SeedInt": "SeedB",
            "SeedRegion": "SeedRegionB",
        })
        keep_b = [c for c in ["Season", "TeamB", "SeedLabelB", "SeedB", "SeedRegionB"] if c in sb.columns]
        df = df.merge(sb[keep_b], on=["Season", "TeamB"], how="left")

    # ===== 2) 如果之前已经 merge 过导致出现 _x/_y，这里做一次规范化 =====
    for base_col in ["SeedLabelA", "SeedLabelB", "SeedA", "SeedB", "SeedRegionA", "SeedRegionB"]:
        x_col = f"{base_col}_x"
        y_col = f"{base_col}_y"

        if base_col not in df.columns:
            if x_col in df.columns and y_col in df.columns:
                df[base_col] = df[x_col].combine_first(df[y_col])
            elif x_col in df.columns:
                df[base_col] = df[x_col]
            elif y_col in df.columns:
                df[base_col] = df[y_col]

    # 清理临时后缀列
    drop_cols = []
    for base_col in ["SeedLabelA", "SeedLabelB", "SeedA", "SeedB", "SeedRegionA", "SeedRegionB"]:
        for suf in ["_x", "_y"]:
            c = f"{base_col}{suf}"
            if c in df.columns:
                drop_cols.append(c)
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # ===== 3) bracket 注释 =====
    brackets = build_slot_brackets(slots_df)
    rows = []

    for season, g in df.groupby("Season", sort=False):
        bracket = brackets.get(int(season))
        if bracket is None:
            rows.append(_add_empty_bracket_cols(g))
            continue

        tmp = g.copy()

        # 这里不要再用 tmp.get(...) 直接 zip None
        if "SeedLabelA" not in tmp.columns or "SeedLabelB" not in tmp.columns:
            rows.append(_add_empty_bracket_cols(tmp))
            continue

        seed_a = tmp["SeedLabelA"].fillna("").astype(str).tolist()
        seed_b = tmp["SeedLabelB"].fillna("").astype(str).tolist()

        infos = [bracket.pair_info(a, b) for a, b in zip(seed_a, seed_b)]
        info_df = pd.DataFrame(infos, index=tmp.index)

        # bracket 结果优先覆盖同名列
        overlap = [c for c in info_df.columns if c in tmp.columns]
        if overlap:
            tmp = tmp.drop(columns=overlap)

        tmp = pd.concat([tmp, info_df], axis=1)
        rows.append(tmp)

    out = pd.concat(rows, axis=0, ignore_index=True) if rows else _add_empty_bracket_cols(df)
    out = _finalize_bracket_cols(out)
    return out


def _add_empty_bracket_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in [
        "SeedLabelA", "SeedLabelB", "SeedRegionA", "SeedRegionB",
        "same_region", "cross_region", "bracket_meeting_possible",
        "bracket_lca_slot", "bracket_earliest_round", "bracket_path_len_sum",
    ]:
        if c not in out.columns:
            out[c] = np.nan
    return _finalize_bracket_cols(out)



def _finalize_bracket_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "SeedA" in out.columns and "SeedB" in out.columns:
        out["seed_diff"] = out["SeedA"] - out["SeedB"]
        out["seed_sum"] = out["SeedA"] + out["SeedB"]
        out["seed_abs_diff"] = (out["SeedA"] - out["SeedB"]).abs()
    out["same_region"] = out.get("same_region", np.nan)
    out["cross_region"] = out.get("cross_region", np.nan)
    out["bracket_meeting_possible"] = out.get("bracket_meeting_possible", 0.0).fillna(0.0)
    round_col = out.get("bracket_earliest_round", np.nan)
    out["bracket_round_is_playin"] = (round_col == 0).astype(float)
    for r in [1, 2, 3, 4, 5, 6]:
        out[f"bracket_round_is_r{r}"] = (round_col == r).astype(float)
    if "seed_diff" in out.columns:
        rr = out["bracket_earliest_round"].fillna(6.0)
        out["seed_diff_x_round"] = out["seed_diff"] * rr
        out["seed_abs_diff_x_round"] = out["seed_abs_diff"] * rr
    return out



def build_bracket_prior_model(train_df: pd.DataFrame):
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    cols = [
        c for c in [
            "SeedA", "SeedB", "seed_diff", "seed_abs_diff", "seed_prod",
            "same_region", "cross_region",
            "bracket_meeting_possible",
            "bracket_earliest_round",
            "bracket_path_len_sum",
            "bracket_round_is_playin",
            "bracket_round_is_r1",
            "bracket_round_is_r2",
            "bracket_round_is_r3",
            "bracket_round_is_r4",
            "bracket_round_is_r5",
            "bracket_round_is_r6",
            "seed_diff_x_round",
            "seed_abs_diff_x_round",
        ]
        if c in train_df.columns
    ]

    # 如果没有足够特征，返回 None
    if len(cols) == 0:
        return None

    X = train_df[cols].copy()
    y = train_df["y_win"].to_numpy(dtype=int)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            solver="lbfgs",
            max_iter=5000,
            random_state=42,
        )),
    ])

    # 这里直接传 DataFrame，sklearn 会自己处理
    model.fit(X, y)

    # 不要写 feature_names_in_，改成自定义属性
    model._mania_feature_cols = cols
    return model

def predict_bracket_prior(model, df: pd.DataFrame) -> np.ndarray:
    import numpy as np
    import pandas as pd

    if model is None:
        return np.full(len(df), 0.5, dtype=float)

    cols = getattr(model, "_mania_feature_cols", None)
    if cols is None:
        raise ValueError("Bracket prior model missing _mania_feature_cols")

    X = df.copy()
    for c in cols:
        if c not in X.columns:
            X[c] = np.nan

    X = X[cols]
    return model.predict_proba(X)[:, 1]


def p6_round_lambdas(rounds: np.ndarray, feasible: np.ndarray, base_alpha: float, decay: float) -> np.ndarray:
    r = np.asarray(rounds, dtype=float)
    feasible = np.asarray(feasible, dtype=float)
    r = np.where(np.isnan(r), 6.0, r)
    r_eff = np.maximum(r, 0.0)
    lam = base_alpha * np.power(decay, np.maximum(r_eff - 1.0, 0.0))
    lam = np.where(r_eff == 0.0, np.minimum(0.35, base_alpha * 1.15), lam)
    lam = np.clip(lam, 0.0, 0.35)
    lam = lam * feasible
    return lam



def apply_p6_bracket_postprocess(
    p_base: np.ndarray,
    p_bracket: np.ndarray,
    rounds: np.ndarray,
    feasible: np.ndarray,
    base_alpha: float,
    decay: float,
) -> np.ndarray:
    lam = p6_round_lambdas(rounds, feasible, base_alpha=base_alpha, decay=decay)
    return (1.0 - lam) * np.asarray(p_base, dtype=float) + lam * np.asarray(p_bracket, dtype=float)



def bracket_round_report(df: pd.DataFrame) -> pd.DataFrame:
    req = {"PredAWin", "SeedA", "SeedB", "bracket_earliest_round"}
    if df.empty or not req.issubset(df.columns):
        return pd.DataFrame(columns=["round", "n", "mean_prob_better_seed", "mean_prob_A_win", "mean_seed_gap"])
    tmp = df.copy()
    tmp = tmp[tmp["SeedA"].notna() & tmp["SeedB"].notna()].copy()
    if tmp.empty:
        return pd.DataFrame(columns=["round", "n", "mean_prob_better_seed", "mean_prob_A_win", "mean_seed_gap"])
    tmp["prob_better_seed"] = np.where(tmp["SeedA"] < tmp["SeedB"], tmp["PredAWin"], 1.0 - tmp["PredAWin"])
    tmp["seed_gap"] = (tmp["SeedA"] - tmp["SeedB"]).abs()
    rep = tmp.groupby("bracket_earliest_round", as_index=False).agg(
        n=("PredAWin", "size"),
        mean_prob_better_seed=("prob_better_seed", "mean"),
        mean_prob_A_win=("PredAWin", "mean"),
        mean_seed_gap=("seed_gap", "mean"),
    )
    return rep.rename(columns={"bracket_earliest_round": "round"}).sort_values("round").reset_index(drop=True)



def region_strength_report(df: pd.DataFrame) -> pd.DataFrame:
    req = {"TeamA", "TeamB", "SeedRegionA", "SeedRegionB", "PredAWin"}
    if df.empty or not req.issubset(df.columns):
        return pd.DataFrame(columns=["Region", "AvgPredWinProb", "PairCount"])
    a = df[["TeamA", "SeedRegionA", "PredAWin"]].rename(columns={"TeamA": "TeamID", "SeedRegionA": "Region", "PredAWin": "WinProb"})
    b = df[["TeamB", "SeedRegionB", "PredAWin"]].copy()
    b["WinProb"] = 1.0 - b["PredAWin"]
    b = b.rename(columns={"TeamB": "TeamID", "SeedRegionB": "Region"})[["TeamID", "Region", "WinProb"]]
    all_rows = pd.concat([a, b], axis=0, ignore_index=True)
    rep = all_rows.groupby("Region", as_index=False).agg(
        AvgPredWinProb=("WinProb", "mean"),
        PairCount=("WinProb", "size"),
    )
    return rep.sort_values("AvgPredWinProb", ascending=False).reset_index(drop=True)
