from __future__ import annotations

import numpy as np
import pandas as pd


def seed_to_int(seed: str | float | int | None) -> float:
    """
    将种子字符串如 'W01', 'X16b' 转成数值 1, 16
    缺失则返回 np.nan
    """
    if seed is None or (isinstance(seed, float) and np.isnan(seed)):
        return np.nan
    s = str(seed)
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits == "":
        return np.nan
    return float(int(digits[:2]))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def clip_probs(p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(p, lo, hi)


def shrink_probs(p: np.ndarray, k: float) -> np.ndarray:
    """
    向 0.5 收缩
    p <- 0.5 + k * (p - 0.5)
    """
    return 0.5 + k * (p - 0.5)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_true - y_prob) ** 2))


def ensure_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")