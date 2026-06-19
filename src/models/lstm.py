"""LSTM - a single GLOBAL deep model trained on windowed sequences from every
state. Each state is scaled to [0, 1] by its own history so the network sees
comparable magnitudes whether it is Wyoming or California; predictions are
inverse-scaled back to dollars per state.

Like the XGBoost model, the 8-week forecast is generated recursively.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

from .. import config as C

tf.random.set_seed(C.RANDOM_STATE)
np.random.seed(C.RANDOM_STATE)

WINDOW = 12  # weeks of context fed to the network


class StateScaler:
    """Min-max scaler fit on a single state's training history."""
    def __init__(self, values):
        self.lo = float(np.min(values))
        self.hi = float(np.max(values))
        self.rng = max(self.hi - self.lo, 1e-9)

    def transform(self, v):
        return (np.asarray(v, dtype=float) - self.lo) / self.rng

    def inverse(self, v):
        return np.asarray(v, dtype=float) * self.rng + self.lo


def _windows(scaled: np.ndarray, window: int):
    X, y = [], []
    for i in range(len(scaled) - window):
        X.append(scaled[i:i + window])
        y.append(scaled[i + window])
    return np.array(X), np.array(y)


def build_training_set(train_map: dict[str, pd.Series]):
    """Stack windowed sequences from all states; keep each state's scaler."""
    scalers, Xs, ys = {}, [], []
    for state, s in train_map.items():
        if len(s) <= WINDOW + 1:
            continue
        sc = StateScaler(s.values)
        scalers[state] = sc
        X, y = _windows(sc.transform(s.values), WINDOW)
        Xs.append(X)
        ys.append(y)
    X = np.concatenate(Xs)[..., None]   # (samples, window, 1)
    y = np.concatenate(ys)
    return X, y, scalers


def train_global(X, y):
    model = Sequential([
        Input((WINDOW, 1)),
        LSTM(48, activation="tanh"),
        Dense(24, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    es = EarlyStopping(patience=6, restore_best_weights=True)
    model.fit(X, y, epochs=40, batch_size=64, validation_split=0.1,
              verbose=0, callbacks=[es])
    return model


def recursive_forecast(model, history: pd.Series, scaler: StateScaler,
                       steps: int) -> np.ndarray:
    scaled = list(scaler.transform(history.values))
    preds = []
    for _ in range(steps):
        window = np.array(scaled[-WINDOW:])[None, :, None]
        nxt = float(model.predict(window, verbose=0)[0, 0])
        preds.append(nxt)
        scaled.append(nxt)
    out = scaler.inverse(np.array(preds))
    return np.clip(out, 0, None)
