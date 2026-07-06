"""OOS head-to-head: t2 (recalibrated threshold) vs incumbent ($125k).
Primary gate = per-window log-loss improvement with a paired bootstrap CI<0.
    python train/validate_threshold.py data/bnb_aggtrades.parquet <CUTOFF_MS> \
        models/db_ptb_bnb_15m_t2.joblib <THR> models/db_ptb_bnb_15m_t1.joblib 125000
"""
import os, sys
import numpy as np, pandas as pd, joblib
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.train_db_model import reconstruct_windows  # noqa: E402

def _proba(bundle, X):
    raw = bundle["model"].predict_proba(X)[:, 1]
    cal = bundle["calibrator"]
    return cal.predict(raw) if cal is not None else raw

def eval_bundle(bundle, X, y):
    p = np.clip(_proba(bundle, X), 1e-6, 1-1e-6)
    return {"logloss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "acc": accuracy_score(y, (p >= 0.5).astype(int))}

def _per_window_logloss(bundle, X, y):
    p = np.clip(_proba(bundle, X), 1e-6, 1-1e-6)
    return -(y*np.log(p) + (1-y)*np.log(1-p))   # per-window loss vector

def bootstrap_diff_ci(a, b, n=10000, seed=0):
    """Paired bootstrap on (a-b). Returns (mean_diff, lo95, hi95)."""
    a = np.asarray(a); b = np.asarray(b); d = a - b
    rng = np.random.default_rng(seed); m = len(d)
    means = np.array([d[rng.integers(0, m, m)].mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def align_by_ws(X2, y2, ws2, X1, y1, ws1):
    """Return aligned (X2a, y2a, X1a, y1a, common_ws) restricted to the sorted
    intersection of ws_ids, so paired bootstrap compares identical windows."""
    idx2 = {ws: i for i, ws in enumerate(ws2)}
    idx1 = {ws: i for i, ws in enumerate(ws1)}
    common = sorted(set(idx2) & set(idx1))
    r2 = [idx2[ws] for ws in common]
    r1 = [idx1[ws] for ws in common]
    return (np.asarray(X2)[r2], np.asarray(y2)[r2],
            np.asarray(X1)[r1], np.asarray(y1)[r1],
            common)

def main():
    pq, cutoff = sys.argv[1], int(sys.argv[2])
    b2, thr2 = joblib.load(sys.argv[3]), float(sys.argv[4])
    b1, thr1 = joblib.load(sys.argv[5]), float(sys.argv[6])
    df = pd.read_parquet(pq).sort_values("ts")
    oos = df[df["ts"] > cutoff]                 # purged: strictly after train cutoff
    W = int(os.environ.get("DBM_WINDOW_S", "900")); M = int(os.environ.get("DBM_MONITOR_START_S", "840"))
    X2, y2, ws2 = reconstruct_windows(oos, thr2, W, M)
    X1, y1, ws1 = reconstruct_windows(oos, thr1, W, M)
    # Descriptive per-bundle metrics on each bundle's OWN (unaligned) window set —
    # different N per bundle. NOT the gate; the gate below uses the ws_id-aligned
    # intersection for a valid paired comparison.
    m2, m1 = eval_bundle(b2, X2, y2), eval_bundle(b1, X1, y1)
    print(f"  t2   (${thr2:,.0f}): {m2}")
    print(f"  inc  (${thr1:,.0f}): {m1}")
    # Align by ws_id intersection so paired bootstrap compares identical windows
    X2a, y2a, X1a, y1a, common_ws = align_by_ws(X2, y2, ws2, X1, y1, ws1)
    n_common = len(common_ws)
    if n_common == 0:
        print("  ERROR: no overlapping windows between t2 and inc — cannot run paired test. FAIL")
        return
    print(f"  aligned windows: {n_common} common (t2 had {len(y2)}, inc had {len(y1)})")
    ll2 = _per_window_logloss(b2, X2a, y2a); ll1 = _per_window_logloss(b1, X1a, y1a)
    md, lo, hi = bootstrap_diff_ci(ll2, ll1)
    verdict = "PASS — t2 better (CI<0)" if hi < 0 else "FAIL — not a CI-backed improvement"
    print(f"  per-window logloss diff (t2-inc): mean={md:+.4f} CI=[{lo:+.4f},{hi:+.4f}] -> {verdict}")

if __name__ == "__main__":
    main()
