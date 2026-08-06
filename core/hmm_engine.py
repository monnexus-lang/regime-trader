"""HMM Regime Detection Engine.

The HMM is a VOLATILITY CLASSIFIER. It detects whether the market
is in a calm, moderate, or turbulent volatility environment. It does NOT
predict price direction. The strategy layer uses the volatility
classification to set portfolio allocation — be fully invested when
conditions are calm, reduce when turbulent.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from hmmlearn import hmm

logger = logging.getLogger(__name__)


@dataclass
class RegimeInfo:
    """Metadata for a single regime state."""
    regime_id: int
    regime_name: str
    expected_return: float
    expected_volatility: float
    recommended_strategy_type: str
    max_leverage_allowed: float
    max_position_size_pct: float
    min_confidence_to_act: float


@dataclass
class RegimeState:
    """Current regime detection state."""
    label: str
    state_id: int
    probability: float
    state_probabilities: dict[int, float]
    timestamp: datetime
    is_confirmed: bool = True
    consecutive_bars: int = 0


REGIME_LABELS: dict[int, list[str]] = {
    2: ["BEAR", "BULL"],
    3: ["BEAR", "NEUTRAL", "BULL"],
    4: ["CRASH", "BEAR", "BULL", "EUPHORIA"],
    5: ["CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"],
    6: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
    7: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "NEUTRAL", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
}

STRATEGY_TYPES: dict[str, str] = {
    "CRASH": "defensive",
    "STRONG_BEAR": "defensive",
    "BEAR": "defensive",
    "WEAK_BEAR": "cautious",
    "NEUTRAL": "cautious",
    "WEAK_BULL": "aggressive",
    "BULL": "aggressive",
    "STRONG_BULL": "aggressive",
    "EUPHORIA": "aggressive",
}


class HMMEngine:
    """Hidden Markov Model for market regime classification.

    Features:
        - Automatic model selection via BIC (tests n_components = 3-7)
        - Forward algorithm only (no Viterbi) — no look-ahead bias
        - Regime stability filter (must persist N bars to confirm)
        - Flicker detection for uncertainty mode
        - Model persistence with pickle
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self.model: Optional[hmm.GaussianHMM] = None
        self.n_regimes: int = 0
        self.regime_labels: list[str] = []
        self.regime_infos: list[RegimeInfo] = []
        self._regime_means: np.ndarray = np.array([])
        self._regime_vars: np.ndarray = np.array([])
        self._current_state: Optional[RegimeState] = None
        self._previous_state: Optional[RegimeState] = None
        self._training_date: Optional[datetime] = None
        self._bic_scores: dict[int, float] = {}
        self._previous_alpha: Optional[np.ndarray] = None

        # Stability tracking
        self._consecutive_bars: int = 0
        self._current_regime_id: int = -1
        self._regime_history: list[int] = []  # recent regime IDs for flicker detection

    # ── Training ──────────────────────────────────────────────────────

    def train(self, features: pd.DataFrame) -> dict[int, float]:
        """Train HMM with automatic model selection (3-7 regimes).

        Tests each candidate n_components, selects lowest BIC score.
        Sorts regimes by mean return for labeling.

        Args:
            features: Standardized feature DataFrame with datetime index.

        Returns:
            Dictionary of {n_components: BIC_score} for all candidates.
        """
        candidates = self.config.get("n_candidates", [3, 4, 5, 6, 7])
        n_init = self.config.get("n_init", 10)
        cov_type = self.config.get("covariance_type", "full")
        min_bars = self.config.get("min_train_bars", 252)

        if len(features) < min_bars:
            raise ValueError(
                f"Need at least {min_bars} bars to train, got {len(features)}"
            )

        X = features.values
        best_bic = np.inf
        best_model = None
        best_n = 0
        bic_scores: dict[int, float] = {}

        for n in candidates:
            logger.info(f"Training HMM with n_components={n}...")
            try:
                model, bic = self._train_single(n, X, n_init, cov_type)
                bic_scores[n] = bic
                logger.info(f"  n={n}: BIC={bic:.2f}")

                if bic < best_bic:
                    best_bic = bic
                    best_model = model
                    best_n = n
            except Exception as e:
                logger.warning(f"  n={n}: training failed — {e}")
                bic_scores[n] = np.inf

        if best_model is None:
            raise RuntimeError("No HMM model trained successfully")

        logger.info(f"Selected n_components={best_n} (BIC={best_bic:.2f})")

        self.model = best_model
        self.n_regimes = best_n
        self._training_date = datetime.now()
        self._bic_scores = bic_scores

        # Label regimes by sorting states by mean return
        self.regime_labels = self._label_regimes(best_model, X)

        # Build regime info metadata
        self.regime_infos = self._build_regime_infos()

        # Reset state tracking
        self._previous_alpha = None
        self._consecutive_bars = 0
        self._current_regime_id = -1
        self._regime_history = []
        self._current_state = None
        self._previous_state = None

        return bic_scores

    def _train_single(
        self,
        n_components: int,
        X: np.ndarray,
        n_init: int = 10,
        covariance_type: str = "full",
    ) -> tuple[hmm.GaussianHMM, float]:
        """Train a single HMM candidate and return (model, BIC_score)."""
        model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type=covariance_type,
            n_iter=1000,
            tol=1e-4,
            random_state=42,
            init_params="stmc",
            params="stmc",
        )
        model.n_init = n_init

        model.fit(X)

        # Compute BIC
        bic = self._compute_bic(model, X)

        return model, bic

    def _compute_bic(self, model: hmm.GaussianHMM, X: np.ndarray) -> float:
        """Compute Bayesian Information Criterion for a trained model.

        BIC = -2 * log_likelihood + n_params * log(n_samples)
        """
        n_states = model.n_components
        n_features = X.shape[1]
        n_samples = X.shape[0]

        # Count parameters:
        #   startprob: n_states - 1 (sums to 1)
        #   transmat: n_states * (n_states - 1) (each row sums to 1)
        #   means: n_states * n_features
        #   covars: depends on covariance_type
        cov_type = model.covariance_type
        if cov_type == "full":
            n_cov_params = n_states * n_features * (n_features + 1) // 2
        elif cov_type == "tied":
            n_cov_params = n_features * (n_features + 1) // 2
        elif cov_type == "diag":
            n_cov_params = n_states * n_features
        elif cov_type == "spherical":
            n_cov_params = n_states
        else:
            n_cov_params = 0

        n_params = (
            (n_states - 1)                      # startprob
            + n_states * (n_states - 1)          # transmat
            + n_states * n_features              # means
            + n_cov_params                       # covars
        )

        log_likelihood = model.score(X)
        bic = -2 * log_likelihood + n_params * np.log(n_samples)

        return bic

    def _label_regimes(self, model: hmm.GaussianHMM, X: np.ndarray) -> list[str]:
        """Sort regimes by mean return and assign human-readable labels.

        Labels are sorted by RETURN (ascending), not volatility.
        The STRATEGY layer sorts by VOLATILITY independently.
        """
        n_states = model.n_components

        # Predict hidden states for training data
        states = model.predict(X)

        # Compute mean return for each state
        # Use the first feature (log_return_1) as the return proxy
        returns = X[:, 0] if X.ndim == 2 else X
        state_means = np.array([
            returns[states == s].mean() if np.any(states == s) else 0.0
            for s in range(n_states)
        ])

        # Sort state indices by mean return (ascending)
        sorted_indices = np.argsort(state_means)
        self._regime_means = state_means[sorted_indices]

        # Sort covars by the same order
        if hasattr(model, "covars_"):
            self._regime_vars = np.array([
                np.trace(model.covars_[i]) if model.covars_[i].ndim == 2 else model.covars_[i]
                for i in sorted_indices
            ])

        # Get labels for this number of regimes
        labels = REGIME_LABELS.get(n_states, [f"STATE_{i}" for i in range(n_states)])

        return labels

    def _build_regime_infos(self) -> list[RegimeInfo]:
        """Build RegimeInfo metadata for each regime based on training stats.

        CRITICAL: Strategy type is assigned by VOLATILITY RANK (0=lowest, 1=highest),
        NOT by label name. "BEAR" can be high-vol or low-vol depending on training.
        The StrategyOrchestrator re-sorts by vol independently, so this must match.
        """
        n_regimes = len(self.regime_labels)
        infos = []

        # Compute vol rank for each regime (0.0 = lowest vol, 1.0 = highest vol)
        if n_regimes > 1 and len(self._regime_vars) >= n_regimes:
            vol_values = np.array([float(self._regime_vars[i]) for i in range(n_regimes)])
            min_v, max_v = vol_values.min(), vol_values.max()
            vol_ranks = (vol_values - min_v) / (max_v - min_v + 1e-10)
        else:
            vol_ranks = np.linspace(0, 1, n_regimes)

        for i, (label, mean_ret, vol_rank) in enumerate(
            zip(self.regime_labels, self._regime_means, vol_ranks)
        ):
            expected_vol = float(self._regime_vars[i]) if len(self._regime_vars) > i else 0.02

            # Assign strategy type by VOLATILITY RANK, not label
            if vol_rank <= 0.33:
                strat_type = "aggressive"
                max_lev = 1.50
                max_pos = 1.0
            elif vol_rank >= 0.67:
                strat_type = "defensive"
                max_lev = 1.0
                max_pos = 0.50
            else:
                strat_type = "cautious"
                max_lev = 1.0
                max_pos = 0.70

            min_conf = self.config.get("min_confidence", 0.55)

            infos.append(RegimeInfo(
                regime_id=i,
                regime_name=label,
                expected_return=float(mean_ret),
                expected_volatility=expected_vol,
                recommended_strategy_type=strat_type,
                max_leverage_allowed=max_lev,
                max_position_size_pct=max_pos,
                min_confidence_to_act=min_conf,
            ))

        return infos

    # ── Prediction (Forward Algorithm — NO LOOK-AHEAD BIAS) ────────────

    def predict_regime_filtered(self, features: np.ndarray) -> RegimeState:
        """Predict current regime using forward algorithm only.

        CRITICAL: This uses ONLY past and present data. Unlike model.predict()
        which runs Viterbi on the entire sequence (look-ahead bias), this
        computes P(state_t | observations_1:t) via the forward algorithm.

        Args:
            features: Feature vector or sequence for current prediction.

        Returns:
            RegimeState with current regime label, probability, and metadata.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        features = np.asarray(features)

        # If we get a 1D vector, reshape to 2D
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Run forward algorithm
        alpha = self._forward_pass(features, self._previous_alpha)
        self._previous_alpha = alpha.copy()  # Cache for next call

        # Current state distribution
        current_probs = alpha[-1] if alpha.ndim == 2 else alpha
        state_probs = {i: float(p) for i, p in enumerate(current_probs)}

        # Most likely current state
        state_id = int(np.argmax(current_probs))
        probability = float(current_probs[state_id])

        # Get label
        if state_id < len(self.regime_labels):
            label = self.regime_labels[state_id]
        else:
            label = f"STATE_{state_id}"

        # Stability and flicker tracking
        confirmed = self._update_stability(state_id)
        consecutive = self._consecutive_bars

        self._previous_state = self._current_state
        self._current_state = RegimeState(
            label=label,
            state_id=state_id,
            probability=probability,
            state_probabilities=state_probs,
            timestamp=datetime.now(),
            is_confirmed=confirmed,
            consecutive_bars=consecutive,
        )

        # Log regime changes
        if self._previous_state is not None and self._previous_state.state_id != state_id:
            if confirmed:
                logger.info(
                    f"Regime CHANGE confirmed: {self._previous_state.label} → {label} "
                    f"(prob={probability:.2%})"
                )
            else:
                logger.warning(
                    f"Regime change detected: {self._previous_state.label} → {label} "
                    f"(prob={probability:.2%}) — awaiting confirmation"
                )

        return self._current_state

    def _forward_pass(
        self,
        obs: np.ndarray,
        alpha_prev: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run forward algorithm (filtered inference).

        Computes P(state_t | observations_1:t) using ONLY past and present data.

        Args:
            obs: Observation sequence, shape (n_steps, n_features).
            alpha_prev: Previous alpha vector for online update. If None,
                       computes full forward pass for the entire sequence.

        Returns:
            Normalized alpha: P(state_t | observations_1:t) for each step.
        """
        model = self.model
        if model is None:
            raise RuntimeError("Model not trained.")

        n_steps = obs.shape[0]
        n_states = model.n_components

        # Compute emission probabilities for all steps
        emissions = np.zeros((n_steps, n_states))
        for t in range(n_steps):
            emissions[t] = self._emission_prob(obs[t])

        # Log domain for numerical stability
        alphas = np.zeros((n_steps, n_states))

        if alpha_prev is not None and n_steps == 1:
            # Online update: use cached alpha from previous step
            alpha = alpha_prev.copy()
            # alpha_t = (alpha_{t-1} @ transmat) * emission_prob(obs_t)
            alpha = alpha @ model.transmat_
            alpha = alpha * emissions[0]
            # Normalize
            alpha_sum = alpha.sum()
            if alpha_sum > 0:
                alpha = alpha / alpha_sum
            alphas[0] = alpha
        else:
            # Full forward pass
            for t in range(n_steps):
                if t == 0:
                    alpha = model.startprob_ * emissions[t]
                else:
                    alpha = alphas[t - 1] @ model.transmat_
                    alpha = alpha * emissions[t]
                # Normalize
                alpha_sum = alpha.sum()
                if alpha_sum > 0:
                    alpha = alpha / alpha_sum
                alphas[t] = alpha

        return alphas

    def _emission_prob(self, obs: np.ndarray) -> np.ndarray:
        """Compute emission probability P(obs | state) for each state.

        Uses the model's learned means and covariances.
        Multivariate Gaussian emission probability.
        """
        model = self.model
        if model is None:
            raise RuntimeError("Model not trained.")

        n_states = model.n_components
        probs = np.zeros(n_states)

        for s in range(n_states):
            mean = model.means_[s]
            covar = model.covars_[s]

            # Ensure covar is 2D
            if covar.ndim == 1:
                covar = np.diag(covar)

            # Mahalanobis distance
            diff = obs - mean
            try:
                # Use Cholesky for numerical stability
                L = np.linalg.cholesky(covar)
                solved = np.linalg.solve(L, diff)
                mahalanobis = solved @ solved

                # Log determinant
                log_det = 2 * np.sum(np.log(np.diag(L)))

                # Log likelihood
                n_features = len(obs)
                log_prob = -0.5 * (n_features * np.log(2 * np.pi) + log_det + mahalanobis)
                probs[s] = np.exp(log_prob)
            except np.linalg.LinAlgError:
                # Fallback: add small regularization
                covar_reg = covar + np.eye(covar.shape[0]) * 1e-6
                try:
                    L = np.linalg.cholesky(covar_reg)
                    solved = np.linalg.solve(L, diff)
                    mahalanobis = solved @ solved
                    log_det = 2 * np.sum(np.log(np.diag(L)))
                    n_features = len(obs)
                    log_prob = -0.5 * (n_features * np.log(2 * np.pi) + log_det + mahalanobis)
                    probs[s] = np.exp(log_prob)
                except np.linalg.LinAlgError:
                    probs[s] = 1e-10

        # Normalize
        prob_sum = probs.sum()
        if prob_sum > 0:
            probs = probs / prob_sum
        else:
            probs = np.ones(n_states) / n_states

        return probs

    def _update_stability(self, new_regime_id: int) -> bool:
        """Update stability tracking. Returns True if regime is confirmed.

        A regime is confirmed after persisting for stability_bars consecutive bars.
        """
        stability_bars = self.config.get("stability_bars", 3)

        if new_regime_id == self._current_regime_id:
            self._consecutive_bars += 1
        else:
            self._consecutive_bars = 1
            self._current_regime_id = new_regime_id

        # Track for flicker detection
        self._regime_history.append(new_regime_id)
        flicker_window = self.config.get("flicker_window", 20)
        if len(self._regime_history) > flicker_window:
            self._regime_history.pop(0)

        return self._consecutive_bars >= stability_bars

    # ── Stability / Flicker ────────────────────────────────────────────

    def detect_regime_change(self, new_regime: RegimeState) -> bool:
        """Return True only if the regime change is confirmed (persisted N bars)."""
        if self._current_state is None:
            return True  # First prediction always counts as a change
        return (
            new_regime.state_id != self._current_state.state_id
            and new_regime.is_confirmed
        )

    def get_regime_stability(self) -> int:
        """Return number of consecutive bars in current regime."""
        return self._consecutive_bars

    def get_regime_flicker_rate(self) -> int:
        """Return number of regime changes in the flicker window."""
        if len(self._regime_history) < 2:
            return 0
        changes = sum(
            1 for i in range(1, len(self._regime_history))
            if self._regime_history[i] != self._regime_history[i - 1]
        )
        return changes

    def is_flickering(self) -> bool:
        """Return True if flicker rate exceeds threshold."""
        flicker_rate = self.get_regime_flicker_rate()
        threshold = self.config.get("flicker_threshold", 4)
        return flicker_rate > threshold

    # ── Utilities ──────────────────────────────────────────────────────

    def predict_regime_proba(self, features: np.ndarray) -> dict[int, float]:
        """Return probability distribution over all regimes."""
        state = self.predict_regime_filtered(features)
        return state.state_probabilities

    def get_transition_matrix(self) -> Optional[np.ndarray]:
        """Return the learned transition probability matrix."""
        if self.model is None:
            return None
        return self.model.transmat_

    def save_model(self, path: Path) -> None:
        """Persist trained model and metadata to disk."""
        if self.model is None:
            raise RuntimeError("No model to save.")

        data = {
            "model": self.model,
            "n_regimes": self.n_regimes,
            "regime_labels": self.regime_labels,
            "regime_infos": self.regime_infos,
            "regime_means": self._regime_means,
            "regime_vars": self._regime_vars,
            "training_date": self._training_date,
            "bic_scores": self._bic_scores,
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)

        logger.info(f"Model saved to {path}")

    def load_model(self, path: Path) -> bool:
        """Load trained model and metadata from disk. Returns True on success."""
        if not path.exists():
            logger.warning(f"Model file not found: {path}")
            return False

        try:
            with open(path, "rb") as f:
                data = pickle.load(f)

            self.model = data["model"]
            self.n_regimes = data["n_regimes"]
            self.regime_labels = data["regime_labels"]
            self.regime_infos = data["regime_infos"]
            self._regime_means = data["regime_means"]
            self._regime_vars = data["regime_vars"]
            self._training_date = data["training_date"]
            self._bic_scores = data["bic_scores"]

            # Reset state
            self._previous_alpha = None
            self._consecutive_bars = 0
            self._current_regime_id = -1
            self._regime_history = []
            self._current_state = None
            self._previous_state = None

            logger.info(f"Model loaded from {path} (trained: {self._training_date})")
            return True

        except Exception as e:
            logger.error(f"Failed to load model from {path}: {e}")
            return False

    def get_regime_info(self, regime_id: int) -> Optional[RegimeInfo]:
        """Return RegimeInfo for a given regime ID."""
        for info in self.regime_infos:
            if info.regime_id == regime_id:
                return info
        return None

    def get_all_regime_infos(self) -> list[RegimeInfo]:
        """Return all regime info objects."""
        return self.regime_infos.copy()
