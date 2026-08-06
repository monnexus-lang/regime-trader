"""Signal Generator — Jump Model primary, HMM confirmation.

Pipeline:
    1. Get primary regime from Jump Model (λ=50, calibrated 2015-2017)
    2. Get confirmation regime from HMM (parallel, no decision power)
    3. If both agree → high confidence, use Jump Model allocation
    4. If disagree → apply dampening factor (configurable, default 0.8x)
    5. Log both regimes + agreement status every cycle
    6. Map regime to strategy via StrategyOrchestrator
    7. Validate through RiskManager
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from core.hmm_engine import HMMEngine, RegimeState
from core.jump_model import JumpModel, JumpRegimeState
from core.regime_strategies import Signal, StrategyOrchestrator
from core.risk_manager import PortfolioState, RiskManager
from data.feature_engineering import compute_features

logger = logging.getLogger(__name__)


class SignalGenerator:
    """Jump Model primary + HMM confirmation signal generator.

    Validated on 6 historical crisis windows (2008-2024): Jump Model beats
    1.0x buy-and-hold in 5/6 windows. HMM now serves as confirmation only.
    """

    def __init__(
        self,
        jump_model: JumpModel,
        hmm_engine: HMMEngine,
        strategy_orchestrator: StrategyOrchestrator,
        risk_manager: RiskManager,
        config: dict,
    ) -> None:
        self.jump = jump_model
        self.hmm = hmm_engine
        self.strategies = strategy_orchestrator
        self.risk = risk_manager
        self.config = config
        self._agree_count: int = 0
        self._disagree_count: int = 0
        self._last_jump_label: str = "NEUTRAL"
        self._last_hmm_label: str = "NEUTRAL"

    @property
    def agreement_rate(self) -> float:
        total = self._agree_count + self._disagree_count
        return self._agree_count / total if total > 0 else 0.0

    def generate(
        self,
        symbols: list[str],
        bars_dict: dict[str, pd.DataFrame],
        portfolio: PortfolioState,
    ) -> tuple[list[Signal], list[dict[str, str]]]:
        """Generate signals using Jump Model primary with HMM confirmation."""
        primary_symbol = symbols[0]
        if primary_symbol not in bars_dict:
            logger.warning(f"No bars found for primary symbol {primary_symbol}")
            return [], []

        primary_bars = bars_dict[primary_symbol]
        # prune=False keeps the FULL 14-feature set so live training and prediction
        # use identical dimensions (pruning is data-dependent and would otherwise
        # cause broadcast mismatches between the trained model and live input).
        features = compute_features(primary_bars, prune=False)

        if len(features) < 5:
            logger.warning(f"Not enough features ({len(features)} rows)")
            return [], []

        latest_features = features.iloc[-1:].values

        # 1. Jump Model — primary regime decision
        jump_regime = self.jump.predict(latest_features)
        jump_label = jump_regime.label
        jump_prob = jump_regime.probability
        self._last_jump_label = jump_label

        # 2. HMM — confirmation signal (logged only, no decision power)
        try:
            hmm_regime = self.hmm.predict_regime_filtered(latest_features)
            hmm_label = hmm_regime.label
            hmm_prob = hmm_regime.probability
        except Exception as e:
            # Resilient recovery: try reloading the persisted model once
            try:
                from pathlib import Path
                model_path = Path(__file__).parent.parent / "models" / "hmm_SPY.pkl"
                if model_path.exists() and self.hmm.load_model(model_path):
                    hmm_regime = self.hmm.predict_regime_filtered(latest_features)
                    hmm_label = hmm_regime.label
                    hmm_prob = hmm_regime.probability
                    logger.info(f"HMM model auto-reloaded from {model_path}")
                else:
                    raise
            except Exception as e2:
                hmm_label = "ERROR"
                hmm_prob = 0.0
                logger.warning(f"HMM prediction failed: {e}. Reload failed: {e2}")
        self._last_hmm_label = hmm_label

        # 3. Agreement check
        labels_agree = jump_label == hmm_label
        if labels_agree:
            self._agree_count += 1
        else:
            self._disagree_count += 1

        dampening = 1.0
        if not labels_agree:
            dampening = self.config.get("hmm_disagreement_dampening", 0.8)
            logger.info(
                f"REGIME DISAGREE: Jump={jump_label}({jump_prob:.0%}) "
                f"HMM={hmm_label}({hmm_prob:.0%}) — dampening {dampening:.0%}"
            )
        else:
            logger.info(
                f"REGIME AGREE: {jump_label} "
                f"(Jump={jump_prob:.0%}, HMM={hmm_prob:.0%})"
            )

        # 4. Check flickering (Jump Model uses adaptive penalty, less prone)
        is_flickering = self.jump._current_state is not None and \
            self.jump._current_state.state_id != self.hmm._current_regime_id

        # 5. Generate signals — Jump Model regime drives strategy
        raw_signals = self.strategies.generate_signals(
            symbols, bars_dict,
            RegimeState(
                label=jump_label,
                state_id=jump_regime.state_id,
                probability=jump_prob,
                state_probabilities=jump_regime.state_probabilities,
                timestamp=jump_regime.timestamp,
                is_confirmed=True,
                consecutive_bars=jump_regime.consecutive_bars,
            ),
            is_flickering,
        )

        if not raw_signals:
            logger.info(f"No signals generated for Jump regime: {jump_label}")
            return [], []

        # Apply dampening if HMM disagreed
        if dampening < 1.0:
            for sig in raw_signals:
                sig.position_size_pct *= dampening
                sig.leverage = min(sig.leverage, 1.0)
                sig.reasoning += f" [HMM CONFLICT — {dampening:.0%} dampening]"

        # 6. Validate through risk manager
        approved: list[Signal] = []
        rejected: list[dict[str, str]] = []

        for signal in raw_signals:
            decision = self.risk.validate_signal(signal, portfolio)
            if decision.approved:
                approved.append(signal)
                self.risk.record_trade(signal.symbol, signal.direction)
                logger.info(
                    f"SIGNAL APPROVED: {signal.symbol} {signal.direction} "
                    f"size={signal.position_size_pct:.0%} lev={signal.leverage:.2f}x "
                    f"[Jump={jump_label}/HMM={hmm_label}"
                    f"{' CONFLICT' if not labels_agree else ''}]"
                )
            else:
                rejected.append({
                    "symbol": signal.symbol,
                    "reason": decision.rejection_reason,
                })

        return approved, rejected
