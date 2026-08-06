import alpaca.trading.requests as r
import alpaca.data.requests as dr
import alpaca.data.live as dl

print("=== TRADING REQUESTS ===")
print([x for x in dir(r) if not x.startswith('_')])

print("\n=== DATA REQUESTS ===")
print([x for x in dir(dr) if not x.startswith('_')])

print("\n=== DATA LIVE ===")
print([x for x in dir(dl) if not x.startswith('_')])

import alpaca
print(f"\nalpaca-py version: {alpaca.__version__}")
