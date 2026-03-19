from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .utils import brier_score


class MarginToProbCalibrator:
    """
    自动在 Platt(logistic) 与 isotonic 间选择更优校准器。
    """
    def __init__(self) -> None:
        self.kind = None
        self.platt = LogisticRegression(solver="lbfgs", max_iter=2000)
        self.iso = IsotonicRegression(out_of_bounds="clip")

    def fit(self, margin_hat: np.ndarray, y_win: np.ndarray) -> "MarginToProbCalibrator":
        X = np.asarray(margin_hat).reshape(-1, 1)
        y = np.asarray(y_win).astype(int)

        self.platt.fit(X, y)
        p_platt = self.platt.predict_proba(X)[:, 1]
        s_platt = brier_score(y, p_platt)

        self.iso.fit(np.asarray(margin_hat, dtype=float), y)
        p_iso = self.iso.predict(np.asarray(margin_hat, dtype=float))
        s_iso = brier_score(y, p_iso)

        self.kind = "isotonic" if s_iso < s_platt else "platt"
        return self

    def predict_proba(self, margin_hat: np.ndarray) -> np.ndarray:
        x = np.asarray(margin_hat, dtype=float)
        if self.kind == "isotonic":
            return self.iso.predict(x)
        return self.platt.predict_proba(x.reshape(-1, 1))[:, 1]


def simple_weighted_ensemble(prob_list: list[np.ndarray], weights: list[float]) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    out = np.zeros_like(prob_list[0], dtype=float)
    for p, w in zip(prob_list, weights):
        out += w * p
    return out
