# trading-models

Trained model artifacts and training code for the crypto up/down prediction
bots (used by [`polymarket-predictor`](https://github.com/vatupelage/polymarket-predictor)
and [`predictfun-btc-bot`](https://github.com/vatupelage/predictfun-btc-bot)).

## The models

Calibrated gradient-boosted classifiers over **dollar bars** (information-driven
bars sampled by traded volume, not clock time). Each predicts
`P(close > price-to-beat)` for a crypto up/down window; the bot takes the
predicted side.

### Naming

```
db_ptb_<symbol>[_<timeframe>][_t1|_t2].joblib
```

- `<symbol>` — `btc` (default, unlabeled = BTC 5m), `eth`, `sol`, `xrp`, `doge`, `bnb`
- `<timeframe>` — `15m` (absent = 5m)
- `_t1`, `_t2` — alternate dollar-bar threshold (bar-size) retrains
- `db_ptb_1y` — BTC trained on a 1-year window; `db_ptb_btc_ref` — reference BTC

Each artifact is a scikit-learn/joblib pipeline including the probability
calibrator. Load with `joblib.load(...)`; feature construction lives in
`live_trader/db_features.py` + `dollar_bars.py` in the predictor repo.

## Training

- `train/stageA.py` — Stage-A predictivity screen (is there signal at all?)
- `train/train_db_model.py` / `train_db_model_stream.py` — fit + calibrate
- `train/calibrate_threshold.py` / `validate_threshold.py` — decision-threshold selection & OOS validation

## Caveat — no net edge

These models are published as an engineering artifact, **not** as profitable
signals. Bias-controlled, fee-aware evaluation (see the predictor repo) found
the per-\$1 net-of-fee edge is statistically zero: the calibrated probabilities
are honest, but the Polymarket crypto taker fee (≈0.07·p·(1−p) per share)
exceeds the signal. Predictivity ≠ tradeable edge.

---

## Support

If this work helped you, you can support me:

- **USDT** (ERC-20): `0xfba2de3360ae0d98ec44216191d143bc28676af5`
- **USDC** (ERC-20): `0xfba2de3360ae0d98ec44216191d143bc28676af5`
- **BTC**: `14EVe4ejvXrSS6s34AUBP9TMoSsuzShJ8o`

Have a vibe-coding project you'd like to collaborate on? Get in touch: **rawanaholdingslk@gmail.com**
