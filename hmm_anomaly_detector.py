"""Anomaly detection on sensor data using a Gaussian HMM (hmmlearn)."""

import os
import numpy as np
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM

TRAIN_CSV = "data/normal.csv"   # one column of normal readings
TEST_CSV = "data/stream.csv"    # one column of test readings
WINDOW = 40                     # sliding window length
PERCENTILE = 1                  # threshold = 1st percentile of normal scores
rng = np.random.default_rng(42)


# ---------- 1. Data ----------
def simulate(n, anomalies=False):
    """Fake machine: 3 regimes (idle / running / high load)."""
    means, stds = [1.0, 4.0, 7.0], [0.3, 0.5, 0.4]
    x, state = [], 1
    for _ in range(n):
        x.append(rng.normal(means[state], stds[state]))
        if rng.random() < 0.04:
            state = rng.integers(3)
    x = np.array(x)
    truth = np.zeros(n, dtype=bool)
    if anomalies:
        x[300:320] += 6                              # spike
        x[700:750] = 12 + rng.normal(0, 0.4, 50)     # stuck high
        x[1100:1150] += rng.normal(0, 2.5, 50)       # noisy
        truth[[*range(300, 320), *range(700, 750), *range(1100, 1150)]] = True
    return x, truth


if os.path.exists(TRAIN_CSV) and os.path.exists(TEST_CSV):
    train = np.loadtxt(TRAIN_CSV, delimiter=",", ndmin=1)
    test = np.loadtxt(TEST_CSV, delimiter=",", ndmin=1)
    truth = None
else:
    print("CSV files not found -> using simulated data")
    train, _ = simulate(4000)
    test, truth = simulate(1500, anomalies=True)

mean, std = train.mean(), train.std()
train_s, test_s = (train - mean) / std, (test - mean) / std


# ---------- 2. Model selection (pick number of hidden states by BIC) ----------
best_model, best_bic = None, np.inf
print("states   BIC")
for k in range(1, 7):
    model = GaussianHMM(n_components=k, covariance_type="diag",
                        n_iter=100, random_state=0).fit(train_s[:, None])
    n_params = (k - 1) + k * (k - 1) + 2 * k
    bic = -2 * model.score(train_s[:, None]) + n_params * np.log(len(train_s))
    print(f"{k:>6}   {bic:.1f}")
    if bic < best_bic:
        best_model, best_bic = model, bic
print(f"Chosen hidden states: {best_model.n_components}")


# ---------- 3. Threshold from normal (training) windows ----------
def score(window):
    """Log-likelihood per sample of one window."""
    return best_model.score(window[:, None]) / len(window)


train_scores = [score(train_s[i:i + WINDOW]) for i in range(0, len(train_s) - WINDOW, 5)]
threshold = np.percentile(train_scores, PERCENTILE)
print(f"Threshold: {threshold:.3f}")


# ---------- 4. Sliding window over the test stream ----------
scores, flagged = [], np.zeros(len(test_s), dtype=bool)
for end in range(WINDOW, len(test_s) + 1):
    s = score(test_s[end - WINDOW:end])
    scores.append(s)
    if s < threshold:
        flagged[end - WINDOW:end] = True       # mark the whole window

if truth is not None:
    tp = (flagged & truth).sum()
    precision = tp / max(flagged.sum(), 1)
    recall = tp / truth.sum()
    print(f"Precision: {precision:.2f}  Recall: {recall:.2f}")


# ---------- 5. Plot ----------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax1.plot(test, lw=0.8, label="Sensor")
edges = np.flatnonzero(np.diff(np.r_[0, flagged.astype(int), 0]))
for start, stop in zip(edges[::2], edges[1::2]):
    ax1.axvspan(start, stop, color="red", alpha=0.3)
ax1.set_title("Sensor readings (red = detected anomaly)")
ax2.plot(range(WINDOW - 1, len(test_s)), scores, color="green", lw=0.8)
ax2.axhline(threshold, color="red", ls="--", label="Threshold")
ax2.set_title("Window log-likelihood")
ax2.legend()
plt.tight_layout()
plt.savefig("anomaly_detection.png", dpi=150)
plt.show()
