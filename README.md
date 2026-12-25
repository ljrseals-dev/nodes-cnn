# Nodes CNN

**Status:** trained with `train_numpy.py`, a NumPy port of the same network (gradient-checked). The PyTorch `model.py` and `train.py` have still **not** been run, and these numbers are not their output.

## Results (test set, 864 samples, 5 seeds, synthetic data)

| Planted signal | CNN accuracy (mean) | Logistic regression | Regime-aware oracle |
|---|---|---|---|
| 0 (control) | 50.7% | 50.5% | 50% in expectation |
| 0.15 (default) | 50.5% | 49.9% | 54.4% |
| 0.5 (positive control) | 54.0% | not run | 66.0% |

At the default signal the CNN does not beat the no-edge control. At 0.5 it learns part of the edge. Validation loss rises after the first few epochs while train loss falls (overfitting). The oracle knows the true regime, which no model is given.

## Run

```bash
pip install torch numpy
python model.py                # expects: torch.Size([4, 2]) 20706
python dataset.py              # leak check
python train.py                # synthetic data with a planted edge
python train.py --signal 0     # control: no edge exists
```

## A. Architecture

**Fact:** LeNet-5 (LeCun et al., 1998) has 7 layers after its 32x32 input. [VERIFIED: from my knowledge of the paper, not re-fetched]

**Assumption:** "Nodes CNN" is my definition: that layout in 1D, on 32 bars x 5 features.

| Layer | Op | Kernel / stride | Output (C x L) | Activation | Parameters |
|---|---|---|---|---|---|
| Input | OHLCV features | - | 5 x 32 | - | 0 |
| C1 | Conv1d | 5 / 1 | 6 x 28 | tanh | 5*6*5+6 = 156 |
| S2 | AvgPool | 2 / 2 | 6 x 14 | - | 0 |
| C3 | Conv1d | 5 / 1 | 16 x 10 | tanh | 6*16*5+16 = 496 |
| S4 | AvgPool | 2 / 2 | 16 x 5 | - | 0 |
| C5 | Conv1d | 5 / 1 | 120 x 1 | tanh | 16*120*5+120 = 9,720 |
| F6 | Linear | - | 84 | tanh | 120*84+84 = 10,164 |
| Out | Linear | - | 2 | softmax | 84*2+2 = 170 |
| **Total** | | | | | **20,706** |

Departures from LeNet-5: C3 is fully connected to S2, pooling has no trainable weights, and the output is linear + softmax in place of RBF units.

## Data, labels, metrics (all assumptions)

- Returns are synthetic AR(1) with a momentum / mean-reversion regime switch. Volume is noise linked to move size.
- Label: whether the close rises on the bar after the window.
- Chronological 70/15/15 split, 32-sample embargo, scaler fit on train only.
- The best epoch is picked on validation; test is scored once.
- Sharpe proxy: long/short each bar, 1 bp per unit turnover, scaled by sqrt(252). The synthetic bars have no calendar, so it is not an annualized Sharpe.
- With signal=0.15, even a model that knew the regime would average about 54.8% accuracy (0.5 + arcsin(0.15)/pi). Far above that suggests a bug.

## C. Log schema (`logs/run_<UTC timestamp>.jsonl`)

`logs/` sits beside the scripts (assumption: you did not mean the filesystem root `/logs`).

| Field | Meaning |
|---|---|
| timestamp | UTC, ISO 8601 |
| run_id | random 12 hex characters |
| config_hash | SHA-256 of the config, first 16 characters |
| epoch | 1..N; 0 marks the final test row |
| loss | class-weighted train loss (null on test row) |
| val_loss | unweighted validation log-loss (null on test row) |
| metric | object: accuracy, majority_baseline, log_loss, sharpe_proxy |
| seed | sets model and data randomness |
| git_commit | HEAD, or "nogit" |
| notes | free text |

## D. Failure log

The first five rows are known pitfalls entered in advance, not failures observed in a run.

| Failure mode | Symptom | Root cause | Fix | Date |
|---|---|---|---|---|
| Look-ahead bias | Implausibly high accuracy | Window includes bar t+1 | Window ends at t; tamper-the-future check | 2026-12-24 |
| Non-stationarity / regime shift | Val good, test poor | Relationship changes over time | Walk-forward evaluation (not yet built) | 2026-12-24 |
| Small-sample overfitting | Train loss falls, val loss rises | Too many parameters for the signal | Weight decay, best-val epoch; compare seeds | 2026-12-24 |
| Normalization leakage | Backtest beats live | Scaler fit on all data | Fit on train only | 2026-12-24 |
| Class imbalance | Predicts one class | Up/down skew | Class weights; report majority baseline | 2026-12-24 |
| Edge not learned | Test accuracy matches the no-edge control | Likely too little data for a weak, switching signal (not tested) | Try more bars; longer window | 2026-12-24 |
| Build environment | `model.py`, `train.py` unrun | No network to install PyTorch | Run the commands above locally | 2026-12-24 |

## E. Honesty audit

| Claim | Label |
|---|---|
| JEPA on S&P 500 futures: 3.4M params, val loss 0.781, profit factor 1.63 to 2.61 | **[UNVERIFIED]** You marked it verified, but two searches did not find it. That does not prove it is false. Send the source. |
| Microsoft TRA raises IC 0.053 to 0.059 | [VERIFIED] In the paper, against an Attention LSTM baseline: https://ar5iv.labs.arxiv.org/html/2106.12950 |
| TRA is a GNN/attention model | **Correction:** it is a router plus predictors on an LSTM or Transformer backbone, not a GNN. [VERIFIED, same source] |
| Microsoft HIST is graph-based, not a CNN | [VERIFIED] from the paper's title ("Graph-based Framework"): https://ideas.repec.org/p/arx/papers/2106.12950.html |
| Sun used SPRT on server telemetry | [VERIFIED] https://patents.google.com/patent/US7269536 |
| Sun used Mann-Kendall change-point detection | [VERIFIED] https://patents.google.com/patent/US7542995 (a patent; not evidence of deployment, and not trading or CNN) |
| Contents of ljrseals-dev and apple-cider | **Not checked by me.** Taken from your description; no code from them is used. |

Other assumptions: every item under "Data, labels, metrics", the architecture choices, AdamW, learning rate 1e-3, batch 64, 15 epochs.

### Needed before this could be a real trading system

- Real OHLCV data: instrument, bar size, date range, adjustment method.
- Your trading scripts and Drive files, pasted or uploaded. **Not provided so far; this is the synthetic baseline only.**
- Real costs, slippage, position limits and execution timing.
- Walk-forward testing, several seeds, simple baselines (logistic regression, momentum rule) and paper trading.

# Nodes CNN

**Status:** trained with `train_numpy.py`, a NumPy port of the same network (gradient-checked). The PyTorch `model.py` and `train.py` have still **not** been run, and these numbers are not their output.

## Results (test set, 864 samples, 5 seeds, synthetic data)

| Planted signal | CNN accuracy (mean) | Logistic regression | Regime-aware oracle |
|---|---|---|---|
| 0 (control) | 50.7% | 50.5% | 50% in expectation |
| 0.15 (default) | 50.5% | 49.9% | 54.4% |
| 0.5 (positive control) | 54.0% | not run | 66.0% |

At the default signal the CNN does not beat the no-edge control. At 0.5 it learns part of the edge. Validation loss rises after the first few epochs while train loss falls (overfitting). The oracle knows the true regime, which no model is given.

## Run

```bash
pip install torch numpy
python model.py                # expects: torch.Size([4, 2]) 20706
python dataset.py              # leak check
python train.py                # synthetic data with a planted edge
python train.py --signal 0     # control: no edge exists
```

## A. Architecture

**Fact:** LeNet-5 (LeCun et al., 1998) has 7 layers after its 32x32 input. [VERIFIED: from my knowledge of the paper, not re-fetched]

**Assumption:** "Nodes CNN" is my definition: that layout in 1D, on 32 bars x 5 features.

| Layer | Op | Kernel / stride | Output (C x L) | Activation | Parameters |
|---|---|---|---|---|---|
| Input | OHLCV features | - | 5 x 32 | - | 0 |
| C1 | Conv1d | 5 / 1 | 6 x 28 | tanh | 5*6*5+6 = 156 |
| S2 | AvgPool | 2 / 2 | 6 x 14 | - | 0 |
| C3 | Conv1d | 5 / 1 | 16 x 10 | tanh | 6*16*5+16 = 496 |
| S4 | AvgPool | 2 / 2 | 16 x 5 | - | 0 |
| C5 | Conv1d | 5 / 1 | 120 x 1 | tanh | 16*120*5+120 = 9,720 |
| F6 | Linear | - | 84 | tanh | 120*84+84 = 10,164 |
| Out | Linear | - | 2 | softmax | 84*2+2 = 170 |
| **Total** | | | | | **20,706** |

Departures from LeNet-5: C3 is fully connected to S2, pooling has no trainable weights, and the output is linear + softmax in place of RBF units.

## Data, labels, metrics (all assumptions)

- Returns are synthetic AR(1) with a momentum / mean-reversion regime switch. Volume is noise linked to move size.
- Label: whether the close rises on the bar after the window.
- Chronological 70/15/15 split, 32-sample embargo, scaler fit on train only.
- The best epoch is picked on validation; test is scored once.
- Sharpe proxy: long/short each bar, 1 bp per unit turnover, scaled by sqrt(252). The synthetic bars have no calendar, so it is not an annualized Sharpe.
- With signal=0.15, even a model that knew the regime would average about 54.8% accuracy (0.5 + arcsin(0.15)/pi). Far above that suggests a bug.

## C. Log schema (`logs/run_<UTC timestamp>.jsonl`)

`logs/` sits beside the scripts (assumption: you did not mean the filesystem root `/logs`).

| Field | Meaning |
|---|---|
| timestamp | UTC, ISO 8601 |
| run_id | random 12 hex characters |
| config_hash | SHA-256 of the config, first 16 characters |
| epoch | 1..N; 0 marks the final test row |
| loss | class-weighted train loss (null on test row) |
| val_loss | unweighted validation log-loss (null on test row) |
| metric | object: accuracy, majority_baseline, log_loss, sharpe_proxy |
| seed | sets model and data randomness |
| git_commit | HEAD, or "nogit" |
| notes | free text |

## D. Failure log

The first five rows are known pitfalls entered in advance, not failures observed in a run.

| Failure mode | Symptom | Root cause | Fix | Date |
|---|---|---|---|---|
| Look-ahead bias | Implausibly high accuracy | Window includes bar t+1 | Window ends at t; tamper-the-future check | 2026-12-24 |
| Non-stationarity / regime shift | Val good, test poor | Relationship changes over time | Walk-forward evaluation (not yet built) | 2026-12-24 |
| Small-sample overfitting | Train loss falls, val loss rises | Too many parameters for the signal | Weight decay, best-val epoch; compare seeds | 2026-12-24 |
| Normalization leakage | Backtest beats live | Scaler fit on all data | Fit on train only | 2026-12-24 |
| Class imbalance | Predicts one class | Up/down skew | Class weights; report majority baseline | 2026-12-24 |
| Edge not learned | Test accuracy matches the no-edge control | Likely too little data for a weak, switching signal (not tested) | Try more bars; longer window | 2026-12-24 |
| Build environment | `model.py`, `train.py` unrun | No network to install PyTorch | Run the commands above locally | 2026-12-24 |

## E. Honesty audit

| Claim | Label |
|---|---|
| JEPA on S&P 500 futures: 3.4M params, val loss 0.781, profit factor 1.63 to 2.61 | **[UNVERIFIED]** You marked it verified, but two searches did not find it. That does not prove it is false. Send the source. |
| Microsoft TRA raises IC 0.053 to 0.059 | [VERIFIED] In the paper, against an Attention LSTM baseline: https://ar5iv.labs.arxiv.org/html/2106.12950 |
| TRA is a GNN/attention model | **Correction:** it is a router plus predictors on an LSTM or Transformer backbone, not a GNN. [VERIFIED, same source] |
| Microsoft HIST is graph-based, not a CNN | [VERIFIED] from the paper's title ("Graph-based Framework"): https://ideas.repec.org/p/arx/papers/2106.12950.html |
| Sun used SPRT on server telemetry | [VERIFIED] https://patents.google.com/patent/US7269536 |
| Sun used Mann-Kendall change-point detection | [VERIFIED] https://patents.google.com/patent/US7542995 (a patent; not evidence of deployment, and not trading or CNN) |
| Contents of ljrseals-dev and apple-cider | **Not checked by me.** Taken from your description; no code from them is used. |

Other assumptions: every item under "Data, labels, metrics", the architecture choices, AdamW, learning rate 1e-3, batch 64, 15 epochs.

### Needed before this could be a real trading system

- Real OHLCV data: instrument, bar size, date range, adjustment method.
- Your trading scripts and Drive files, pasted or uploaded. **Not provided so far; this is the synthetic baseline only.**
- Real costs, slippage, position limits and execution timing.
- Walk-forward testing, several seeds, simple baselines (logistic regression, momentum rule) and paper trading.

