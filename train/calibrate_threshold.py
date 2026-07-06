# train/calibrate_threshold.py
"""Pick the dollar-bar threshold so the median bar lasts ~20-30s on the data.
    python train/calibrate_threshold.py data/aggtrades.parquet
Prints median bar duration for a grid of thresholds; choose one near 25s."""
import os
import sys
import statistics as st

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live_trader.dollar_bars import DollarBarBuilder


def median_duration(trades, threshold):
    b = DollarBarBuilder(threshold)
    durs = []
    for ts, price, qty in trades:
        bar = b.add_trade(price, qty, int(ts))
        if bar:
            durs.append(bar["duration"])
    return st.median(durs) if durs else None, len(durs)


def main():
    df = pd.read_parquet(sys.argv[1])
    grid = ([float(x) for x in sys.argv[2].split(",")]
            if len(sys.argv) > 2
            else [1e6, 2e6, 5e6, 1e7, 2e7, 5e7])
    cutoff = df["ts"].max() - 24 * 3600 * 1000
    day = df[df["ts"] >= cutoff]
    trades = list(zip(day["ts"].values, day["price"].values, day["qty"].values))
    print(f"calibrating on {len(trades):,} trades (last 24h)")
    for thr in grid:
        med, n = median_duration(trades, thr)
        print(f"  threshold=${thr:>12,.0f}  median_dur={med}  bars={n}")


if __name__ == "__main__":
    main()
