"""Synthetic OHLCV windows. NumPy only. ASSUMPTION: this is not market data."""
import numpy as np

def synthetic_ohlcv(n=6000, seed=0, signal=0.15):
    """Regime-switching AR(1) returns. signal=0 gives a no-edge control."""
    rng = np.random.default_rng(seed)
    r, phi = np.zeros(n), signal
    for t in range(1, n):
        if rng.random() < 0.01:
            phi = -phi                      # momentum <-> mean reversion
        r[t] = phi * r[t-1] + rng.normal(0, 0.01)
    close = 100 * np.exp(np.cumsum(r))
    prev = np.r_[100.0, close[:-1]]
    open_ = prev * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    vol = np.exp(rng.normal(12, 0.3, n) + 10 * np.abs(r))
    return np.stack([open_, high, low, close, vol], axis=1)

def features(ohlcv):
    """Causal: row i uses only bars i and i+1 of the raw series."""
    pc = ohlcv[:-1, 3:4]
    px = np.log(ohlcv[1:, :4] / pc)
    dv = np.log(ohlcv[1:, 4:5] / ohlcv[:-1, 4:5])
    return np.concatenate([px, dv], axis=1).astype(np.float32)

def make_splits(ohlcv, window=32, fracs=(0.7, 0.15)):
    """Chronological split, `window`-sample embargo, scaler fit on train only.
    Returns {name: (X[N,5,window], y[N], next_return[N])}."""
    f = features(ohlcv)
    ends = np.arange(window - 1, len(f) - 1)        # last bar inside a window
    a = int(len(ends) * fracs[0])
    b = int(len(ends) * (fracs[0] + fracs[1]))
    parts = {"train": ends[:a], "val": ends[a+window:b], "test": ends[b+window:]}
    seen = f[:parts["train"][-1] + 1]
    z = (f - seen.mean(0)) / (seen.std(0) + 1e-8)
    out = {}
    for name, e in parts.items():
        X = np.stack([z[t-window+1:t+1].T for t in e])
        nxt = f[e + 1, 3]                           # close-to-close, bar t+1
        out[name] = (X, (nxt > 0).astype(np.int64), nxt)
    return out

def metrics(p_up, y, ret, cost=1e-4):
    p = np.clip(p_up, 1e-7, 1 - 1e-7)
    pos = np.where(p > 0.5, 1.0, -1.0)
    pnl = pos * ret - cost * np.abs(np.diff(pos, prepend=0.0))
    return {
        "accuracy": float(((p > 0.5) == y).mean()),
        "majority_baseline": float(max(y.mean(), 1 - y.mean())),
        "log_loss": float(-(y*np.log(p) + (1-y)*np.log(1-p)).mean()),
        "sharpe_proxy": float(pnl.mean() / (pnl.std() + 1e-12) * np.sqrt(252)),
    }

if __name__ == "__main__":
    raw = synthetic_ohlcv()
    base = make_splits(raw)
    ends = np.arange(31, len(raw) - 2)
    a, b = int(len(ends) * 0.7), int(len(ends) * 0.85)
    # (first raw bar to tamper with, splits whose inputs must not change)
    checks = [(ends[a-1] + 2, ["train"]),          # just past the scaler fit
              (ends[b-1] + 3, ["train", "val"])]   # just past the last val label
    for cut, frozen in checks:
        changed = raw.copy()
        changed[cut:] *= 3.0
        after = make_splits(changed)
        for k in frozen:
            assert np.array_equal(base[k][0], after[k][0]), f"LEAK into {k}"
    for k, (X, y, _) in base.items():
        print(k, X.shape, "up_frac=%.3f" % y.mean())
    print("leak check passed")
