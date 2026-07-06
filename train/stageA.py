"""Stage-A per-asset predictivity check for the dollar-bar PTB model.

  python train/stageA.py SYMBOL data/<sym>_aggtrades.parquet models/db_ptb_<sym>.joblib [5m|15m]

Timeframe (default 5m): 5m -> window=300s, decision at secs_to_close=240 (matches
the live BTC bot). 15m -> window=900s, decision at secs_to_close=420 (enter 7 min
before close). Bar size is microstructure granularity (window-independent), so the
same per-asset threshold is reused for both timeframes.

Auto-picks the dollar-bar threshold (median bar ~27s on the last 24h, to match
BTC's reference), trains XGB+LGBM with isotonic calibration on a chronological
70/10/20 split, and reports test Brier/logloss/accuracy.

It deliberately SKIPS the buy-low money backtest: that needs logged Polymarket
asks per window, which only exist for BTC. Running it on an alt silently pairs
alt features with BTC asks/outcomes (garbage). Money validation is Stage B
(live paper-logging on the all-markets server). See task #43."""
import os
import sys
import statistics as st

import numpy as np
import pandas as pd
import joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live_trader.dollar_bars import DollarBarBuilder
from live_trader.db_features import FEATURE_NAMES
from train.train_db_model import build_bars, make_dataset

TARGET_DUR_S = 27.0  # match BTC reference bar duration
TF = {"5m": (300, 240), "15m": (900, 420)}  # window_s, monitor_start_s (secs_to_close)


def pick_threshold(df):
    """Scan a wide grid on the last 24h; return the threshold whose median bar
    duration is closest to TARGET_DUR_S."""
    cutoff = df["ts"].max() - 24 * 3600 * 1000
    day = df[df["ts"] >= cutoff]
    trades = list(zip(day["ts"].values, day["price"].values, day["qty"].values))
    grid = [25e3, 50e3, 75e3, 100e3, 125e3, 150e3, 200e3, 250e3, 300e3,
            500e3, 1e6, 2e6]
    best, best_gap = None, 1e18
    print(f"  threshold scan (last 24h, {len(trades):,} trades):")
    for thr in grid:
        b = DollarBarBuilder(thr)
        durs = [bar["duration"] for ts, p, q in trades
                if (bar := b.add_trade(float(p), float(q), int(ts)))]
        if not durs:
            continue
        med = st.median(durs)
        flag = ""
        if abs(med - TARGET_DUR_S) < best_gap:
            best, best_gap, flag = thr, abs(med - TARGET_DUR_S), " <-- pick"
        print(f"    ${thr:>10,.0f}  median={med:6.1f}s  bars={len(durs)}{flag}")
    return best


def main():
    symbol, parquet, out = sys.argv[1].upper(), sys.argv[2], sys.argv[3]
    tf = sys.argv[4] if len(sys.argv) > 4 else "5m"
    window_s, monitor_start_s = TF[tf]
    df = pd.read_parquet(parquet).sort_values("ts").reset_index(drop=True)
    print(f"[{symbol} {tf}] loaded {len(df):,} trades "
          f"(window={window_s}s decision@s2c={monitor_start_s}s)")
    threshold = pick_threshold(df)
    print(f"[{symbol} {tf}] chosen threshold = ${threshold:,.0f}")
    bars = build_bars(df, threshold)
    print(f"[{symbol} {tf}] {len(bars):,} dollar bars")
    X, y, _ = make_dataset(df, bars, threshold, window_s=window_s,
                           monitor_start_s=monitor_start_s)
    print(f"[{symbol} {tf}] reconstructed windows: {len(y):,}  up-rate={y.mean():.3f}")

    n = len(y); i_tr, i_ca = int(0.70 * n), int(0.80 * n)
    Xtr, ytr = X[:i_tr], y[:i_tr]
    Xca, yca = X[i_tr:i_ca], y[i_tr:i_ca]
    Xte, yte = X[i_ca:], y[i_ca:]
    spw = (ytr == 0).sum() / max(1, (ytr == 1).sum())

    candidates = {
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            eval_metric="logloss", n_jobs=4),
        "lightgbm": LGBMClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, class_weight="balanced",
            n_jobs=4, verbose=-1),
    }
    results = {}
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        cal = IsotonicRegression(out_of_bounds="clip")
        cal.fit(model.predict_proba(Xca)[:, 1], yca)
        p_te = cal.predict(model.predict_proba(Xte)[:, 1])
        brier = brier_score_loss(yte, p_te)
        ll = log_loss(yte, np.clip(p_te, 1e-6, 1 - 1e-6))
        acc = accuracy_score(yte, (p_te >= 0.5).astype(int))
        print(f"  {name:9s} test Brier={brier:.4f} logloss={ll:.4f} acc={acc:.3f}")
        results[name] = (model, cal, brier)

    best = min(results, key=lambda k: results[k][2])
    model, cal, brier = results[best]
    print(f"[{symbol}] WINNER={best}  Brier={brier:.4f}  "
          f"(BTC ref: acc~0.626 Brier~0.226)")
    bundle = {"model": model, "calibrator": cal, "feature_names": FEATURE_NAMES,
              "threshold_usd": threshold,
              "window_s": window_s, "monitor_start_s": monitor_start_s,
              "meta": {"symbol": symbol, "tf": tf, "winner": best,
                       "n_train_windows": int(len(y))}}
    joblib.dump(bundle, out)
    print(f"[{symbol}] saved {out}")


if __name__ == "__main__":
    main()
