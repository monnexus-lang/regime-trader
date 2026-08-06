"""Statistical Jump Model for Regime Classification.

Reference: Shu, Yu & Mulvey (2024) "Downside Risk Reduction Using
Regime-Switching Signals: A Statistical Jump Model Approach" (arXiv:2402.05272).

The Jump Model solves:

    argmin_{Θ,S}  Σ_t l(y_t, θ_{s_t}) + λ * Σ_t 1_{s_{t-1} != s_t}

where λ is the jump penalty (tunable). Higher λ → fewer regime transitions.

This is a coordinate-descent solver that alternates between:
  (1) updating cluster centers given a state sequence (k-means step)
  (2) updating the state sequence given cluster centers (Viterbi-like with penalty)

The result is a regime sequence with explicit persistence control that
outperforms standard HMMs when data has irregular volatility patterns.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class JumpRegimeState:
    """Current regime prediction from the Jump Model."""
    label: str
    state_id: int
    probability: float
    state_probabilities: dict[int, float]
    timestamp: datetime
    consecutive_bars: int = 0
    jump_penalty_used: float = 0.0


REGIME_LABELS_JUMP: dict[int, list[str]] = {
    2: ["BEAR", "BULL"],
    3: ["BEAR", "NEUTRAL", "BULL"],
    4: ["CRASH", "BEAR", "BULL", "EUPHORIA"],
    5: ["CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"],
}


class JumpModel:
    """Statistical Jump Model — coordinate descent regime classifier.

    Key difference from HMM: the jump penalty λ explicitly penalizes
    regime switches, producing more persistent state sequences. In the
    HMM, regime persistence is only indirectly controlled via the
    transition matrix, which can lead to flickering.

    Args:
        n_regimes: Number of regimes (2-5).
        jump_penalty: λ parameter — higher = fewer regime changes.
        n_init: Number of random restarts for coordinate descent.
        max_iter: Maximum coordinate descent iterations.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        jump_penalty: float = 50.0,
        n_init: int = 10,
        max_iter: int = 100,
    ) -> None:
        self.n_regimes = n_regimes
        self.jump_penalty = jump_penalty
        self.n_init = n_init
        self.max_iter = max_iter

        # Learned parameters
        self.means_: Optional[np.ndarray] = None          # shape (K, D)
        self.covars_: Optional[np.ndarray] = None          # shape (K, D, D) or (K, D)
        self.state_sequence_: Optional[np.ndarray] = None  # shape (T,)
        self.labels_: list[str] = []
        self._bic: float = np.inf

        # Online inference state
        self._prev_window: Optional[np.ndarray] = None
        self._current_state: Optional[JumpRegimeState] = None
        self._consecutive_bars: int = 0
        self._current_label: str = "NEUTRAL"

    # ── Public API ──────────────────────────────────────────────

    def train(self, features: pd.DataFrame) -> None:
        """Train the Jump Model on a feature DataFrame.

        Runs coordinate descent with multiple restarts and selects
        the lowest-loss solution.

        Args:
            features: Standardized feature DataFrame, T × D.
        """
        X = features.values
        T, D = X.shape

        best_loss = np.inf
        best_means = None
        best_covars = None
        best_states = None

        for init in range(self.n_init):
            # Random initialization: pick K random points as initial means
            rng = np.random.default_rng(seed=42 + init)
            idx = rng.choice(T, self.n_regimes, replace=False)
            means = X[idx].copy()
            states = np.zeros(T, dtype=int)

            # Coordinate descent
            for iteration in range(self.max_iter):
                # Step 1: Assign states given means (with jump penalty)
                states_new = self._assign_states(X, means)

                # Early exit if converged
                if np.array_equal(states_new, states):
                    break
                states = states_new

                # Step 2: Update means given states
                for k in range(self.n_regimes):
                    mask = states == k
                    if mask.sum() > 0:
                        means[k] = X[mask].mean(axis=0)

            # Compute loss
            loss = self._compute_loss(X, means, states)
            if loss < best_loss:
                best_loss = loss
                best_means = means.copy()
                best_states = states.copy()

        # Compute covariances from best assignment
        D = X.shape[1]
        best_covars = np.zeros((self.n_regimes, D, D))
        for k in range(self.n_regimes):
            mask = best_states == k
            if mask.sum() > 1:
                best_covars[k] = np.cov(X[mask], rowvar=False)
            else:
                best_covars[k] = np.eye(D) * 0.01

        self.means_ = best_means
        self.covars_ = best_covars
        self.state_sequence_ = best_states

        # Label regimes by mean return (first feature = log_return_1)
        state_means = np.array([
            X[best_states == k, 0].mean() if (best_states == k).sum() > 0 else 0.0
            for k in range(self.n_regimes)
        ])
        sorted_idx = np.argsort(state_means)
        self.labels_ = REGIME_LABELS_JUMP.get(
            self.n_regimes,
            [f"STATE_{i}" for i in range(self.n_regimes)]
        )
        # Reorder labels so lowest-return state gets first label
        self.labels_ = [self.labels_[i] for i in sorted_idx]

        # Reorder means and covars to match label order
        self.means_ = self.means_[sorted_idx]
        self.covars_ = self.covars_[sorted_idx]

        # Compute BIC for comparison with HMM
        self._bic = self._compute_bic(X)

        logger.info(
            f"Jump Model trained: K={self.n_regimes}, λ={self.jump_penalty}, "
            f"loss={best_loss:.2f}, BIC={self._bic:.2f}, "
            f"labels={self.labels_}"
        )

    def predict(self, features_1d: np.ndarray) -> JumpRegimeState:
        """Predict regime for a single observation using online forward assignment.

        Uses only past and present data — no look-ahead bias.

        Args:
            features_1d: Single feature vector, shape (D,) or (1, D).

        Returns:
            JumpRegimeState with predicted label and probability.
        """
        if self.means_ is None:
            raise RuntimeError("JumpModel not trained. Call train() first.")

        obs = np.asarray(features_1d).ravel()
        D = obs.shape[0]

        # Compute distance to each cluster center
        distances = np.array([
            np.linalg.norm(obs - self.means_[k])
            for k in range(self.n_regimes)
        ])

        # Apply jump penalty to discourage switching from previous state
        if self._current_state is not None:
            prev_id = self._current_state.state_id
            adjusted = distances.copy()
            # Adaptive penalty: scale by the spread of distances so penalty
            # is meaningful relative to the actual data
            d_min, d_max = float(np.min(distances)), float(np.max(distances))
            dist_range = d_max - d_min if d_max > d_min else 1.0
            penalty = self.jump_penalty * 0.01 * dist_range
            for k in range(self.n_regimes):
                if k != prev_id:
                    adjusted[k] += penalty
            state_id = int(np.argmin(adjusted))
        else:
            state_id = int(np.argmin(distances))

        # Build state probabilities from adjusted distances (not raw)
        probs_dist = adjusted if self._current_state is not None else distances
        inv_dist = 1.0 / (probs_dist + 1e-10)
        probs = inv_dist / inv_dist.sum()
        probability = float(probs[state_id])
        state_probs = {i: float(p) for i, p in enumerate(probs)}

        # Get label
        label = self.labels_[state_id] if state_id < len(self.labels_) else f"STATE_{state_id}"

        # Track consecutive bars
        if self._current_state is not None and state_id == self._current_state.state_id:
            self._consecutive_bars += 1
        else:
            self._consecutive_bars = 1

        self._current_state = JumpRegimeState(
            label=label,
            state_id=state_id,
            probability=probability,
            state_probabilities=state_probs,
            timestamp=datetime.now(),
            consecutive_bars=self._consecutive_bars,
            jump_penalty_used=self.jump_penalty,
        )

        return self._current_state

    # ── Internal Methods ─────────────────────────────────────────

    def _assign_states(self, X: np.ndarray, means: np.ndarray) -> np.ndarray:
        """Assign each observation to nearest cluster, with jump penalty.

        Uses dynamic programming: penalize transitions between states
        by λ, producing more persistent regime sequences than naive
        nearest-centroid assignment.
        """
        T = X.shape[0]
        K = self.n_regimes

        # Distance matrix: (T, K)
        dists = np.zeros((T, K))
        for k in range(K):
            dists[:, k] = np.linalg.norm(X - means[k], axis=1)

        # DP: track best path with jump penalty
        dp = np.zeros((T, K))
        back = np.zeros((T, K), dtype=int)

        # t=0: no penalty for first assignment
        dp[0] = dists[0]

        for t in range(1, T):
            for k in range(K):
                # Cost if prev state = j, current = k
                candidates = dp[t - 1] + self.jump_penalty * (np.arange(K) != k).astype(float)
                best_j = int(np.argmin(candidates))
                dp[t, k] = dists[t, k] + candidates[best_j]
                back[t, k] = best_j

        # Backtrack
        states = np.zeros(T, dtype=int)
        states[-1] = int(np.argmin(dp[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = back[t + 1, states[t + 1]]

        return states

    def _compute_loss(self, X: np.ndarray, means: np.ndarray, states: np.ndarray) -> float:
        """Compute total loss = Σ distances + λ * Σ transitions."""
        T = X.shape[0]
        total_dist = 0.0
        for t in range(T):
            total_dist += np.linalg.norm(X[t] - means[states[t]])
        transitions = int((states[1:] != states[:-1]).sum())
        return total_dist + self.jump_penalty * transitions

    def _compute_bic(self, X: np.ndarray) -> float:
        """Compute Bayesian Information Criterion for model comparison."""
        T, D = X.shape
        K = self.n_regimes

        # Parameters: K*D means + K*D*(D+1)/2 covariances (full) + (K-1) state probs
        n_params = K * D + K * D * (D + 1) // 2 + (K - 1)

        # Log-likelihood estimate using Gaussian emission
        log_lik = 0.0
        for t in range(T):
            k = self.state_sequence_[t]
            diff = X[t] - self.means_[k]
            cov = self.covars_[k]
            try:
                L = np.linalg.cholesky(cov + np.eye(D) * 1e-6)
                solved = np.linalg.solve(L, diff)
                mahal = solved @ solved
                log_det = 2 * np.sum(np.log(np.diag(L)))
                log_lik += -0.5 * (D * np.log(2 * np.pi) + log_det + mahal)
            except np.linalg.LinAlgError:
                log_lik += -0.5 * D * np.log(2 * np.pi) - 0.5 * np.sum(diff**2) / 0.01

        bic = -2 * log_lik + n_params * np.log(T)
        return bic

    def get_bic(self) -> float:
        """Return BIC score for comparison with HMM."""
        return self._bic

    def get_labels(self) -> list[str]:
        """Return regime labels sorted by return (ascending)."""
        return self.labels_.copy() if self.labels_ else []

    def get_all_regime_infos(self) -> list:
        """Return RegimeInfo list compatible with StrategyOrchestrator."""
        from core.hmm_engine import RegimeInfo
        if self.means_ is None:
            return []
        infos = []
        for i in range(self.n_regimes):
            ev = float(np.trace(self.covars_[i])) if self.covars_ is not None else 0.02
            st = "aggressive" if i >= self.n_regimes - 1 else ("defensive" if i == 0 else "cautious")
            infos.append(RegimeInfo(
                regime_id=i, regime_name=self.labels_[i],
                expected_return=float(self.means_[i][0]),
                expected_volatility=ev,
                recommended_strategy_type=st,
                max_leverage_allowed=1.5 if st == "aggressive" else 1.0,
                max_position_size_pct=1.0 if st == "aggressive" else (0.80 if st == "cautious" else 0.50),
                min_confidence_to_act=0.30,
            ))
        return infos
