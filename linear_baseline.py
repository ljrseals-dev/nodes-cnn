"""Ridge regression on the CNN's exact splits, with and without regime features.
python linear_baseline.py              synthetic, 5 seeds
python linear_baseline.py btc.json     your data
"""
import sys
import numpy as np
from dataset import synthetic_ohlcv, make_splits, metrics
from log_writer import RunLog
from ohlcv_loader import load_ohlcv_json

def design(X, regime):
    A = X.reshape(len(X), -1).astype(np.float64)
    if regime:                          # r(t) x recent lag-1 co-movement
        r = X[:, 3].astype(np.float64)
        co = r[:, 1:] * r[:, :-1]
        A = np.column_stack([A] + [r[:, -1] * co[:, -L:].mean(1) for L in (8, 16, 31)])
    return np.column_stack([np.ones(len(A)), A])

def fit(data, regime):
    D = {k: design(v[0], regime) for k, v in data.items()}
    A, y = D["train"], data["train"][2].astype(np.float64)
    best = None
    for lam in (1, 10, 100, 1000, 10000):           # chosen on validation only
        P = lam * np.eye(A.shape[1]); P[0, 0] = 0
        w = np.linalg.solve(A.T @ A + P, A.T @ y)
        mse = float(np.mean((D["val"] @ w - data["val"][2]) ** 2))
        if best is None or mse < best[0]:
            best = (mse, lam, w)
    mse, lam, w = best
    p_up = np.where(D["test"] @ w > 0, 0.51, 0.49)  # direction only
    m = metrics(p_up, *data["test"][1:])
    del m["log_loss"]                               # not a probability model
    return m, lam, float(np.mean((A @ w - y) ** 2)), mse

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    runs = [(None, 6000)] if path else [(s, n) for s in (0.0, 0.15) for n in (6000, 60000)]
    for signal, bars in runs:
        for regime in (False, True):
            acc = []
            for seed in range(1 if path else 5):
                raw = load_ohlcv_json(path) if path else synthetic_ohlcv(bars, seed, signal)
                m, lam, tr, va = fit(make_splits(raw), regime)
                cfg = dict(model="ridge", regime=regime, seed=seed, signal=signal,
                           bars=len(raw), data=path or "synthetic", lam=lam)
                RunLog(cfg).write(0, tr, va, m, "ridge baseline; loss is MSE; metric is test")
                acc.append(m["accuracy"])
            print(f"signal={signal} bars={len(raw)} regime_features={regime} "
                  f"acc={np.mean(acc):.4f} per_seed={np.round(acc, 3)}")
