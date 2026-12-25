import argparse, copy, random
import numpy as np
import torch
from torch import nn
from dataset import synthetic_ohlcv, make_splits, metrics
from log_writer import RunLog
from model import NodesCNN

def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(X), 1)[:, 1].numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--signal", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cost", type=float, default=1e-4)
    cfg = vars(ap.parse_args())

    random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"]); torch.use_deterministic_algorithms(True, warn_only=True)

    data = make_splits(synthetic_ohlcv(seed=cfg["seed"], signal=cfg["signal"]))
    X = {k: torch.from_numpy(v[0]) for k, v in data.items()}
    y = torch.from_numpy(data["train"][1])
    counts = torch.bincount(y, minlength=2).float()

    model = NodesCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(weight=len(y) / (2 * counts))
    log = RunLog(cfg)
    best, best_state = float("inf"), None

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(y)).split(cfg["batch"]):
            opt.zero_grad()
            loss = loss_fn(model(X["train"][idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        m = metrics(predict(model, X["val"]), *data["val"][1:], cost=cfg["cost"])
        log.write(epoch, total / len(y), m["log_loss"], m, "val; synthetic")
        print(epoch, round(total / len(y), 4), m)
        if m["log_loss"] < best:
            best, best_state = m["log_loss"], copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    t = metrics(predict(model, X["test"]), *data["test"][1:], cost=cfg["cost"])
    log.write(0, None, None, t, "FINAL TEST (epoch 0 = not a training epoch)")
    print("test", t)
    print("log:", log.path)

if __name__ == "__main__":
    main()
