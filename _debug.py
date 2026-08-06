"""Debug: run one window of backtest and print what's happening."""

import sys, yaml, logging
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
logging.basicConfig(level=logging.WARNING)

from broker.alpaca_client import AlpacaClient
from data.market_data import MarketDataProvider
from data.feature_engineering import compute_features
from core.hmm_engine import HMMEngine
from core.regime_strategies import StrategyOrchestrator

# Load config
config_path = Path(__file__).parent / "config" / "settings.yaml"
config = yaml.safe_load(open(config_path))

# Connect
client = AlpacaClient(config)
client.connect()
provider = MarketDataProvider(client._data_client, None, config)

# Fetch data
start = datetime(2019, 1, 1)
end = datetime(2024, 12, 31)
bars = provider.get_historical_bars("SPY", "1Day", start, end)
print(f"Bars: {len(bars)}")

# Compute features
features = compute_features(bars)
print(f"Features: {len(features)} rows, {len(features.columns)} cols")
print(f"Feature columns: {list(features.columns)}")
print(f"Date range: {features.index[0]} to {features.index[-1]}")

# Train HMM on first 504 bars
train = features.iloc[:504]
print(f"\nTraining on {len(train)} bars ({train.index[0]} to {train.index[-1]})")

hmm = HMMEngine(config["hmm"])
bic_scores = hmm.train(train)
print(f"Selected n_regimes={hmm.n_regimes}")
print(f"Labels: {hmm.regime_labels}")
print(f"Transition matrix:\n{hmm.get_transition_matrix()}")
print(f"Regime means: {hmm._regime_means}")

# Predict on test data
test = features.iloc[504:630]
print(f"\nTesting on {len(test)} bars ({test.index[0]} to {test.index[-1]})")

regime_counts = {}
for i in range(len(test)):
    feat = test.iloc[:i+1].values
    rs = hmm.predict_regime_filtered(feat[-1:])
    regime_counts[rs.label] = regime_counts.get(rs.label, 0) + 1

print(f"\nRegime distribution in test:")
for k, v in sorted(regime_counts.items()):
    print(f"  {k}: {v} bars ({v/len(test)*100:.0f}%)")
