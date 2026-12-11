# Anomaly Detector with Hidden Markov Models

Real-time anomaly detection on machine-sensor data using a Gaussian HMM
(`hmmlearn`). The model learns what *normal* sensor behaviour looks like;
sliding windows of the live stream whose likelihood falls below a learned
threshold are flagged as anomalies.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python hmm_anomaly_detector.py
```

- Without data files it uses simulated sensor data (with fake faults).
- With your own data, put `data/normal.csv` and `data/stream.csv`
  (one column of readings) and run the same command.
- `WINDOW` and `PERCENTILE` can be changed at the top of the script.

## How it works

1. **Preprocessing** - readings are standardised using training mean/std.
2. **Model selection** - Gaussian HMMs with 1 to 6 hidden states are trained
   on the normal data; the one with the **lowest BIC** is chosen.
3. **Threshold** - log-likelihood per sample of sliding windows over the
   normal data; the threshold is its 1st percentile.
4. **Detection** - a window slides over the test stream; if its score is
   below the threshold, it is flagged as an anomaly.
5. **Visualisation** - raw signal with shaded anomaly regions and the window
   score against the threshold.

## Model selection

Add your run's output here (the table printed by the script) along with the
chosen number of hidden states and why, e.g.:

| states | BIC |
|--------|-----|
| 1      | ... |

**Chosen k = ?** - rationale: lowest BIC (best fit with fewest parameters).

## Results

Paste `anomaly_detection.png` and precision / recall / F1 here.

```
![Detection result](anomaly_detection.png)
```

## Project structure

```
hmm-anomaly-detector/
├── hmm_anomaly_detector.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── README.md
```
