"""NumPy port of NodesCNN + train.py, for machines without PyTorch."""
import sys
import numpy as np
from dataset import synthetic_ohlcv, make_splits, metrics
from log_writer import RunLog
from ohlcv_loader import load_ohlcv_json

SHAPES = [(6,5,5), (16,6,5), (120,16,5), (84,120), (2,84)]

def init(rng):
    p = []
    for s in SHAPES:
        k = 1 / np.sqrt(np.prod(s[1:]))
        p += [rng.uniform(-k, k, s), rng.uniform(-k, k, s[0])]
    return p

def conv(x, w, b):
    v = np.lib.stride_tricks.sliding_window_view(x, w.shape[2], axis=2)
    return np.einsum("nclk,ock->nol", v, w, optimize=True) + b[None,:,None], v

def conv_back(g, v, w, in_len):
    dx = np.zeros((g.shape[0], w.shape[1], in_len))
    for k in range(w.shape[2]):
        dx[:, :, k:k+g.shape[2]] += np.einsum("nol,oc->ncl", g, w[:,:,k], optimize=True)
    return dx, np.einsum("nol,nclk->ock", g, v, optimize=True), g.sum((0,2))

def pool(x):
    return 0.5 * (x[:,:,0::2] + x[:,:,1::2])

def forward(p, x):
    w1,b1,w2,b2,w3,b3,w4,b4,w5,b5 = p
    z1,v1 = conv(x, w1, b1); a1 = np.tanh(z1); s2 = pool(a1)
    z3,v3 = conv(s2, w2, b2); a3 = np.tanh(z3); s4 = pool(a3)
    z5,v5 = conv(s4, w3, b3); a5 = np.tanh(z5)[:,:,0]
    a6 = np.tanh(a5 @ w4.T + b4)
    z = a6 @ w5.T + b5
    z = z - z.max(1, keepdims=True)
    q = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return q, (v1,a1,v3,a3,v5,a5,a6)

def loss_grad(p, x, y, cw):
    q, (v1,a1,v3,a3,v5,a5,a6) = forward(p, x)
    n = len(y); w = cw[y]
    loss = -(w * np.log(q[np.arange(n), y] + 1e-12)).sum() / w.sum()
    d = q.copy(); d[np.arange(n), y] -= 1; d *= (w / w.sum())[:,None]
    g5, gb5 = d.T @ a6, d.sum(0)
    d6 = (d @ p[8]) * (1 - a6**2)
    g4, gb4 = d6.T @ a5, d6.sum(0)
    d5 = ((d6 @ p[6]) * (1 - a5**2))[:,:,None]
    ds4, g3, gb3 = conv_back(d5, v5, p[4], 5)
    d3 = np.repeat(ds4, 2, axis=2) * 0.5 * (1 - a3**2)
    ds2, g2, gb2 = conv_back(d3, v3, p[2], 14)
    d1 = np.repeat(ds2, 2, axis=2) * 0.5 * (1 - a1**2)
    _, g1, gb1 = conv_back(d1, v1, p[0], 32)
    return loss, [g1,gb1,g2,gb2,g3,gb3,g4,gb4,g5,gb5]

def grad_check():
    rng = np.random.default_rng(1); p = init(rng)
    x = rng.normal(size=(8,5,32)); y = rng.integers(0,2,8); cw = np.array([0.9,1.1])
    _, g = loss_grad(p, x, y, cw); worst = 0
    for i in range(len(p)):
        for _ in range(4):
            j = tuple(rng.integers(0, s) for s in p[i].shape); old = p[i][j]
            p[i][j] = old + 1e-5; hi = loss_grad(p, x, y, cw)[0]
            p[i][j] = old - 1e-5; lo = loss_grad(p, x, y, cw)[0]
            p[i][j] = old
            worst = max(worst, abs((hi-lo)/2e-5 - g[i][j]))
    return worst

def run(seed, signal, epochs=15, lr=1e-3, batch=64, cost=1e-4,
        bars=6000, path=None):
    cfg = dict(seed=seed, signal=signal, epochs=epochs, lr=lr, batch=batch,
               cost=cost, backend="numpy", bars=bars, data=path or "synthetic")
    rng = np.random.default_rng(seed)
    raw = (load_ohlcv_json(path) if path else
           synthetic_ohlcv(n=bars, seed=seed, signal=signal))
    data = make_splits(raw)
    X, y, _ = data["train"]
    cw = len(y) / (2 * np.bincount(y, minlength=2))
    p = init(rng)
    m_ = [np.zeros_like(a) for a in p]; v_ = [np.zeros_like(a) for a in p]
    log, best, t, hist = RunLog(cfg), None, 0, []
    for ep in range(1, epochs+1):
        order, total = rng.permutation(len(y)), 0.0
        for s in range(0, len(y), batch):
            idx = order[s:s+batch]; loss, g = loss_grad(p, X[idx], y[idx], cw)
            total += loss * len(idx); t += 1
            for i in range(len(p)):                      # AdamW
                p[i] *= 1 - lr * 0.01
                m_[i] = 0.9*m_[i] + 0.1*g[i]; v_[i] = 0.999*v_[i] + 0.001*g[i]**2
                p[i] -= lr * (m_[i]/(1-0.9**t)) / (np.sqrt(v_[i]/(1-0.999**t)) + 1e-8)
        vm = metrics(forward(p, data["val"][0])[0][:,1], *data["val"][1:], cost=cost)
        tl = float(total/len(y)); hist.append((tl, vm["log_loss"]))
        log.write(ep, tl, vm["log_loss"], vm, f"val; {cfg['data']}; numpy")
        if best is None or vm["log_loss"] < best[0]:
            best = (vm["log_loss"], ep, [a.copy() for a in p])
    tm = metrics(forward(best[2], data["test"][0])[0][:,1], *data["test"][1:], cost=cost)
    log.write(0, None, None, tm, f"FINAL TEST; best epoch {best[1]}; numpy")
    return data, tm, best[1], hist

def logistic(data, steps=300, lr=0.1, l2=0.01):
    X, y, _ = data["train"]; A = X.reshape(len(y), -1); w = np.zeros(A.shape[1]); b = 0.0
    for _ in range(steps):
        e = 1/(1+np.exp(-(A@w+b))) - y
        w -= lr*(A.T@e/len(y) + l2*w); b -= lr*e.mean()
    Xt, yt, rt = data["test"]
    return metrics(1/(1+np.exp(-(Xt.reshape(len(yt),-1)@w+b))), yt, rt)

if __name__ == "__main__":
    err = grad_check(); print("grad check max abs error:", err); assert err < 1e-6
    if len(sys.argv) > 1:                        # python train_numpy.py btc.json
        for seed in range(5):
            data, tm, ep, _ = run(seed, None, path=sys.argv[1])
            print(seed, ep, "cnn", tm, "\n      logreg", logistic(data))
        sys.exit()
    for signal in (0.15, 0.0):
        rows = []
        for seed in range(5):
            data, tm, ep, h = run(seed, signal)
            lg = logistic(data); rows.append((tm, lg))
            print(f"signal={signal} seed={seed} best_ep={ep} acc={tm['accuracy']:.4f} "
                  f"maj={tm['majority_baseline']:.4f} logreg={lg['accuracy']:.4f} "
                  f"ll={tm['log_loss']:.4f} sharpe={tm['sharpe_proxy']:.2f} "
                  f"train {h[0][0]:.4f}->{h[-1][0]:.4f} val {h[0][1]:.4f}->{h[-1][1]:.4f}", flush=True)
        for name, i in (("cnn", 0), ("logreg", 1)):
            a = [r[i]["accuracy"] for r in rows]; s = [r[i]["sharpe_proxy"] for r in rows]
            print(f"MEAN signal={signal} {name} acc={np.mean(a):.4f} sd={np.std(a,ddof=1):.4f} sharpe={np.mean(s):.2f}")
