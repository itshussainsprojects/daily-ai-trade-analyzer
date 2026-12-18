"""Walk-forward logistic probabilities and score attribution."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import FEATURES, make_features

def walk_forward(bars, train=200, block=20):
    """Predict after each session close; only mature labels enter each fit."""
    if train < 80 or block < 1 or len(bars) < train + 45:
        raise ValueError("Need train >=80, block >=1, and at least train+45 daily rows.")
    features = make_features(bars)
    forward = bars.Open.shift(-2) / bars.Open.shift(-1) - 1
    ready = int(np.flatnonzero(features.notna().all(axis=1).to_numpy())[0])
    first = ready + train + 3
    results = []
    for start in range(first, len(bars) - 2, block):
        stop = min(start + block, len(bars) - 2)
        # Last training label completes at start-1, before the first test session.
        fit = np.arange(start - train - 2, start - 2)
        y = (forward.iloc[fit] > 0).astype(int)
        if y.nunique() < 2:
            raise ValueError("A training window contained only one target class.")
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(features.iloc[fit], y)
        test = features.iloc[start:stop]
        probabilities = model.predict_proba(test)[:, 1]
        standard = model.named_steps["standardscaler"].transform(test)
        drivers = standard * model.named_steps["logisticregression"].coef_[0]
        for k, j in enumerate(range(start, stop)):
            feature = int(np.abs(drivers[k]).argmax())
            results.append((bars.index[j], probabilities[k], int(forward.iloc[j] > 0),
                            y.mean(), bars.index[fit[-1] + 2], FEATURES[feature],
                            drivers[k, feature]))
    return pd.DataFrame(results, columns=["date", "probability", "up_next_open_to_open",
                       "base_rate", "latest_training_label_known_on",
                       "largest_logit_driver", "signed_logit_contribution"]).set_index("date")
