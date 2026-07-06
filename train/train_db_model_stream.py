# train/train_db_model_stream.py
"""Memory-safe (streaming) trainer for the dollar-bar PTB model.

Identical modelling to train_db_model.py, but ingests the data MONTH BY MONTH so
a multi-year dataset never lives in RAM at once (the non-streaming trainer does
read_parquet(...).sort_values() and peaks ~2x the file size -> OOM on small boxes).

  python3 train/train_db_model_stream.py "data/y1/aggtrades_*.parquet" 1000000 models/db_ptb.joblib

Peak RAM ~= one month of raw trades (~0.4GB) + all dollar bars (small) + the
feature matrix (tiny). Window reconstruction is done per-month using that month's
raw prices; the ~11 windows/yr that straddle a month boundary are skipped
(negligible). Dollar bars are global (carry across months) so the rolling-vol
feature is continuous. The buy-low backtest reads only the most recent months
(where the logged PM windows live).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)                       # so we can import the sibling trainer
from live_trader.dollar_bars import DollarBarBuilder
from live_trader.db_features import build_features, FEATURE_NAMES
import train_db_model as T                      # reuse constants + helpers (no main run)

WINDOW_S = T.WINDOW_S
MONITOR_START_S = T.MONITOR_START_S
DECISION_OFFSET_S = T.DECISION_OFFSET_S
VOL_WINDOW = T.VOL_WINDOW
WS_MS = WINDOW_S * 1000


def stream_build(paths, threshold):
    """Stream monthly parquets -> (bars, X, y, tss). One month in RAM at a time."""
    builder = DollarBarBuilder(threshold)
    bars = []
    X, y, tss = [], [], []
    total_trades = 0
    for path in paths:
        df = pd.read_parquet(path, columns=["ts", "price", "qty"])
        ts = df["ts"].values
        px = df["price"].values.astype(float)
        qty = df["qty"].values.astype(float)
        del df
        total_trades += len(ts)
        # 1) extend the global dollar-bar series with this month's trades
        for t, p, q in zip(ts, px, qty):
            bar = builder.add_trade(float(p), float(q), int(t))
            if bar:
                bars.append(bar)
        bar_end = np.array([b["end_ts"] for b in bars])
        # 2) reconstruct every 5-min window that lies fully inside this month
        t0 = (int(ts[0]) // WS_MS + 1) * WS_MS
        t_last = int(ts[-1])
        ws = t0
        n_before = len(y)
        while ws + WS_MS <= t_last:
            strike = T.price_at(ts, px, ws, "first")
            decision_ts = ws + DECISION_OFFSET_S * 1000
            px_dec = T.price_at(ts, px, decision_ts, "last")
            close_px = T.price_at(ts, px, ws + WS_MS, "last")
            if None in (strike, px_dec, close_px) or strike == 0:
                ws += WS_MS
                continue
            hi = np.searchsorted(bar_end, decision_ts, side="right")
            recent = bars[max(0, hi - VOL_WINDOW):hi]
            drift_pct = (px_dec - strike) / strike * 100.0
            feats = build_features(recent, drift_pct=drift_pct,
                                   secs_to_close=MONITOR_START_S, vol_window=VOL_WINDOW)
            if feats is not None:
                X.append([feats[n] for n in FEATURE_NAMES])
                y.append(1 if close_px > strike else 0)
                tss.append(ws)
            ws += WS_MS
        print(f"  {os.path.basename(path)}: {len(ts):,} trades  "
              f"bars_total={len(bars):,}  +{len(y) - n_before} windows", flush=True)
        del ts, px, qty
    return bars, np.array(X, dtype=float), np.array(y, dtype=int), tss


def main():
    pattern, threshold, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    paths = sorted(glob.glob(pattern))
    if not paths:
        print(f"no parquets match {pattern}"); sys.exit(1)
    print(f"streaming {len(paths)} monthly parquets @ ${threshold:,.0f} threshold ...")
    bars, X, y, tss = stream_build(paths, threshold)
    print(f"  TOTAL: {len(bars):,} dollar bars, {len(y):,} windows, up-rate={y.mean():.3f}")

    # chronological split 70/10/20 (train / calibrate / test) — identical to T
    n = len(y); i_tr, i_ca = int(0.70 * n), int(0.80 * n)
    Xtr, ytr = X[:i_tr], y[:i_tr]
    Xca, yca = X[i_tr:i_ca], y[i_tr:i_ca]
    Xte, yte = X[i_ca:], y[i_ca:]
    spw = (ytr == 0).sum() / max(1, (ytr == 1).sum())

    candidates = {
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            eval_metric="logloss", n_jobs=8),
        "lightgbm": LGBMClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, class_weight="balanced", n_jobs=8),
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
    model, cal, _ = results[best]
    print(f"  WINNER (lowest Brier): {best}")

    # buy-low backtest on logged PM windows — read only the recent months (where
    # the logged windows live) to keep the price-lookup df small.
    logged = T.load_logged_windows()
    print(f"  logged windows for backtest: {len(logged)}")
    recent = paths[-3:] if len(paths) >= 3 else paths
    dfb = pd.concat([pd.read_parquet(p, columns=["ts", "price"]) for p in recent],
                    ignore_index=True).sort_values("ts").reset_index(drop=True)
    T.backtest_buylow(model, cal, dfb, bars, logged)

    bundle = {"model": model, "calibrator": cal, "feature_names": FEATURE_NAMES,
              "threshold_usd": threshold,
              "meta": {"winner": best, "n_train_windows": int(len(y)),
                       "monitor_start_s": MONITOR_START_S, "vol_window": VOL_WINDOW,
                       "n_months": len(paths), "n_bars": len(bars)}}
    joblib.dump(bundle, out)
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
