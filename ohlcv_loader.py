"""Load timestamped OHLCV JSON into an (n, 5) array, oldest bar first."""
import json
import numpy as np

COLS = ["open", "high", "low", "close", "volume"]
TIME_KEYS = ["timestamp", "open_time", "time", "date", "ts"]

def load_ohlcv_json(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):                                  # columnar
        key = next((k for k in TIME_KEYS if k in raw), None)
        if key is None or any(c not in raw for c in COLS):
            raise ValueError(f"need a time column and {COLS}; got {list(raw)}")
        if len({len(raw[c]) for c in COLS + [key]}) != 1:
            raise ValueError("columns differ in length")
        rows = list(zip(raw[key], *(raw[c] for c in COLS)))
    elif raw and isinstance(raw[0], dict):                     # records
        key = next((k for k in TIME_KEYS if k in raw[0]), None)
        if key is None:
            raise ValueError(f"no time key in {list(raw[0])}")
        rows = [[r[key]] + [r[c] for c in COLS] for r in raw]
    else:                                                      # [ts,o,h,l,c,v,...]
        if not raw or len(raw[0]) < 6:
            raise ValueError("rows need [time, open, high, low, close, volume]")
        rows = [r[:6] for r in raw]
    # numeric times sort as numbers; ISO 8601 strings (one format) sort as text
    try:
        times = np.array([float(r[0]) for r in rows])
    except ValueError:
        times = np.array([str(r[0]) for r in rows])
    if len(np.unique(times)) != len(times):
        raise ValueError("duplicate timestamps")
    a = np.array([[float(v) for v in r[1:]] for r in rows])[np.argsort(times)]
    o, h, l, c, v = a.T
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("non-finite, zero or negative value")
    if (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any():
        raise ValueError("high/low inconsistent with open/close")
    if times.dtype.kind == "f" and len(np.unique(np.diff(np.sort(times)))) > 1:
        print("WARNING: bar spacing is not constant (gaps or mixed intervals)")
    return a
