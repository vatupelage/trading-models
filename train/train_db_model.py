# train/train_db_model.py
"""Train the dollar-bar PTB contrarian model.

  python train/train_db_model.py data/aggtrades.parquet <THRESHOLD_USD> models/db_ptb.joblib

Pipeline: build bars -> reconstructed windows (train) -> XGB+LGBM + isotonic
calibration -> metrics -> buy-low backtest on logged windows -> save winner.
"""
import json
import os
import sys
import math
import glob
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
from live_trader.db_features import build_features, FEATURE_NAMES

# Window length + decision instant are env-overridable so the SAME trainer builds
# 5m (300/240) and 15m (900/840) models. Defaults reproduce the original 5m bot
# exactly. The streaming trainer imports these, so it inherits the override too.
WINDOW_S = int(os.environ.get("DBM_WINDOW_S", "300"))
MONITOR_START_S = int(os.environ.get("DBM_MONITOR_START_S", "240"))
DECISION_OFFSET_S = WINDOW_S - MONITOR_START_S  # secs from window open to decision
VOL_WINDOW = 10
FEE_RATE = 0.07                # crypto taker feeRate (verified)


def fee_per_share(p):          # taker fee in $ per share at price p
    return FEE_RATE * p * (1 - p)


def build_bars(df, threshold):
    b = DollarBarBuilder(threshold)
    bars = []
    for ts, price, qty in zip(df["ts"].values, df["price"].values, df["qty"].values):
        bar = b.add_trade(float(price), float(qty), int(ts))
        if bar:
            bars.append(bar)
    return bars


def price_at(df_ts, df_px, t_ms, side):
    """side='first': first trade at/after t_ms; 'last': last trade at/before t_ms."""
    idx = np.searchsorted(df_ts, t_ms)
    if side == "first":
        if idx >= len(df_ts):
            return None
        return float(df_px[idx])
    else:  # last <= t_ms
        if idx == 0:
            return None
        return float(df_px[idx - 1])


def make_dataset(df, bars, threshold, window_s=WINDOW_S,
                 monitor_start_s=MONITOR_START_S, vol_window=VOL_WINDOW):
    """Reconstruct aligned windows; return (X, y, ts_list).
    `window_s` is the market window (300 for 5m, 900 for 15m); `monitor_start_s`
    is secs-to-close at the decision instant (240 for the 5m bot, 420 for the
    15m bot which enters 7 min before close)."""
    decision_offset_s = window_s - monitor_start_s
    df_ts = df["ts"].values
    df_px = df["price"].values
    bar_end = np.array([b["end_ts"] for b in bars])
    t0 = (int(df_ts[0]) // (window_s * 1000) + 1) * (window_s * 1000)
    t_last = int(df_ts[-1])
    X, y, tss = [], [], []
    ws = t0
    while ws + window_s * 1000 <= t_last:
        strike = price_at(df_ts, df_px, ws, "first")
        decision_ts = ws + decision_offset_s * 1000
        px_dec = price_at(df_ts, df_px, decision_ts, "last")
        close_px = price_at(df_ts, df_px, ws + window_s * 1000, "last")
        if None in (strike, px_dec, close_px) or strike == 0:
            ws += window_s * 1000
            continue
        # bars completed by decision time
        hi = np.searchsorted(bar_end, decision_ts, side="right")
        recent = bars[max(0, hi - vol_window):hi]
        drift_pct = (px_dec - strike) / strike * 100.0
        feats = build_features(recent, drift_pct=drift_pct,
                               secs_to_close=monitor_start_s, vol_window=vol_window)
        if feats is not None:
            X.append([feats[n] for n in FEATURE_NAMES])
            y.append(1 if close_px > strike else 0)
            tss.append(ws)
        ws += window_s * 1000
    return np.array(X, dtype=float), np.array(y, dtype=int), tss


def reconstruct_windows(df, threshold, window_s, monitor_start_s):
    """Build (X, y, ws_ids) at the decision instant for every full window.
    X columns follow FEATURE_NAMES order; y=1 if close>PTB. Pure: no I/O."""
    bars = build_bars(df, threshold)
    X, y, ws_ids = make_dataset(df, bars, threshold,
                                window_s=window_s, monitor_start_s=monitor_start_s,
                                vol_window=VOL_WINDOW)
    return X, y, ws_ids


def load_logged_windows():
    """Logged real windows: slug, ws, drift_pct, asks, outcome. From skip+trade history."""
    rows = []
    for path in ("skip_history.jsonl", "trade_history.jsonl", "trade_history_v2.jsonl"):
        for fn in glob.glob(path):
            for line in open(fn):
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                won_key = "would_have_won" if "would_have_won" in d else "won"
                if d.get(won_key) is None or not d.get("slug"):
                    continue
                direction = (d.get("direction") or "").upper()
                won = d[won_key]
                up_won = (1 if won else 0) if direction == "UP" else \
                         (0 if won else 1) if direction == "DOWN" else None
                if up_won is None:
                    continue
                try:
                    ws = int(d["slug"].rsplit("-", 1)[1])
                except Exception:
                    continue
                # NOTE: up_price/down_price are RESOLUTION prices (1.0/0.0), not asks.
                # The real entry asks are top_ask_up/top_ask_down.
                rows.append({"slug": d["slug"], "ws": ws, "up_won": up_won,
                             "ask_up": d.get("top_ask_up"), "ask_down": d.get("top_ask_down")})
    # dedupe by slug
    seen, out = set(), []
    for r in rows:
        if r["slug"] in seen:
            continue
        seen.add(r["slug"])
        out.append(r)
    return out


def feats_for_window(df_ts, df_px, bars, bar_end, ws):
    strike = price_at(df_ts, df_px, ws, "first")
    decision_ts = ws + DECISION_OFFSET_S * 1000
    px_dec = price_at(df_ts, df_px, decision_ts, "last")
    if None in (strike, px_dec) or strike == 0:
        return None
    hi = np.searchsorted(bar_end, decision_ts, side="right")
    recent = bars[max(0, hi - VOL_WINDOW):hi]
    drift_pct = (px_dec - strike) / strike * 100.0
    return build_features(recent, drift_pct=drift_pct,
                          secs_to_close=MONITOR_START_S, vol_window=VOL_WINDOW)


def backtest_buylow(model, calibrator, df, bars, logged,
                    target_ask=0.45, max_ask=0.50, min_conf=0.10, fee_buffer=0.01):
    """Buy-low contrarian backtest on logged windows w/ real PM asks. One ask
    snapshot/window (no dip simulation) => conservative fills at the logged ask."""
    if not logged:
        print("  BACKTEST: 0 logged windows for this horizon — skipping buy-low "
              "backtest (no real asks at this decision time yet).")
        return
    df_ts = df["ts"].values       # ms (normalized by the fetcher)
    df_px = df["price"].values
    bar_end = np.array([b["end_ts"] for b in bars])
    trades = []
    for r in logged:
        feats = feats_for_window(df_ts, df_px, bars, bar_end, r["ws"] * 1000)
        if feats is None:
            continue
        x = np.array([[feats[n] for n in FEATURE_NAMES]], dtype=float)
        p_up = float(model.predict_proba(x)[0, 1])
        if calibrator is not None:
            p_up = float(calibrator.predict([p_up])[0])
        side = "UP" if p_up >= 0.5 else "DOWN"
        p_side = p_up if side == "UP" else 1 - p_up
        ask = r["ask_up"] if side == "UP" else r["ask_down"]
        conf = abs(p_up - 0.5) * 2
        if ask is None or ask <= 0 or ask >= max_ask or conf < min_conf or (p_side - ask) <= fee_buffer:
            continue
        won = (r["up_won"] == 1) if side == "UP" else (r["up_won"] == 0)
        shares = 1.0 / ask
        pnl = (shares - 1.0 if won else -1.0) - fee_per_share(ask) * shares
        trades.append((pnl, won, ask, side))
    if not trades:
        print("  BACKTEST: 0 trades fired (model never beat a sub-0.50 ask).")
        return
    pnls = [t[0] for t in trades]
    n = len(pnls); wins = sum(1 for t in trades if t[1])
    mu = st.mean(pnls); sd = st.stdev(pnls) if n > 1 else 0.0
    tstat = mu / (sd / math.sqrt(n)) if sd else 0.0
    print(f"  BACKTEST buy-low (logged windows, real asks): trades={n} "
          f"win%={100*wins/n:.1f} total=${sum(pnls):+.2f} mean/trade=${mu:+.3f} "
          f"t={tstat:+.2f}")


def main():
    parquet, threshold, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    df = pd.read_parquet(parquet).sort_values("ts").reset_index(drop=True)
    print(f"loaded {len(df):,} trades; building bars @ ${threshold:,.0f} ...")
    bars = build_bars(df, threshold)
    print(f"  {len(bars):,} dollar bars")
    X, y, tss = make_dataset(df, bars, threshold)
    print(f"  reconstructed windows: {len(y):,}  up-rate={y.mean():.3f}")

    # chronological split 70/10/20 (train / calibrate / test)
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
            subsample=0.8, colsample_bytree=0.8, class_weight="balanced", n_jobs=4),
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

    logged = load_logged_windows()
    print(f"  logged windows for backtest: {len(logged)}")
    backtest_buylow(model, cal, df, bars, logged)

    bundle = {"model": model, "calibrator": cal, "feature_names": FEATURE_NAMES,
              "threshold_usd": threshold,
              # top-level so db_model.DbModel reads the window/decision time directly;
              # without window_s a 15m model would be misread as 5m (default 300).
              "window_s": WINDOW_S, "monitor_start_s": MONITOR_START_S,
              "meta": {"winner": best, "n_train_windows": int(len(y)),
                       "window_s": WINDOW_S,
                       "monitor_start_s": MONITOR_START_S, "vol_window": VOL_WINDOW}}
    joblib.dump(bundle, out)
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
