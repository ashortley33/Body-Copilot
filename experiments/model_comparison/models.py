"""Candidate models. Every classical model gets the same budget: 6 configurations.

Tree models take the release features as they are (they handle the missing lag values natively).
Other models get a train-fitted pipeline: one-hot weekday, missing indicator + zero fill for
lags, then standard scaling."""
import os
import time

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from common import SEED

SVM_DAYS = 30000  # cap on SVM training days (seeded subsample); the release train split has 23,151, so no cut there


def daily_prep():
    lags = [1, 2, 3, 4]  # lag1, lag2, lag3, lag7 are the only columns with missing values
    return ColumnTransformer([
        ("weekday", OneHotEncoder(categories=[list(range(7))]), [0]),
        ("lags", make_pipeline(SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
                               StandardScaler()), lags),
    ], remainder=StandardScaler())


def scaled(model):
    return make_pipeline(StandardScaler(), model)


RELEASE_DAILY = dict(max_iter=100, learning_rate=.06, max_leaf_nodes=9, min_samples_leaf=60, l2_regularization=4)
RELEASE_HOURLY = dict(max_iter=120, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=75,
                      l2_regularization=2, max_bins=64)


def hgb(**kw):
    return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **kw)


def vary(base, *changes):
    return [base] + [{**base, **c} for c in changes]


DAILY = {
    "Logistic regression": lambda c: make_pipeline(daily_prep(), LogisticRegression(C=c, max_iter=2000)),
    "Decision tree": lambda c: DecisionTreeClassifier(random_state=SEED, **c),
    "Random forest": lambda c: RandomForestClassifier(n_estimators=300, n_jobs=6, random_state=SEED, **c),
    "HistGradientBoosting (release)": lambda c: hgb(**c),
    "k-nearest neighbors": lambda c: make_pipeline(daily_prep(), KNeighborsClassifier(**c)),
    "SVM (RBF)": lambda c: make_pipeline(daily_prep(), SVC(probability=True, random_state=SEED, **c)),
    "Gaussian naive Bayes": lambda c: make_pipeline(daily_prep(), GaussianNB(var_smoothing=c)),
    "MLP (2 hidden layers)": lambda c: make_pipeline(daily_prep(), MLPClassifier(
        early_stopping=True, max_iter=300, random_state=SEED, **c)),
}
DAILY_GRID = {
    "Logistic regression": [.001, .01, .1, 1, 10, 100],
    "Decision tree": [dict(max_depth=d, min_samples_leaf=m) for d in [3, 5, 8] for m in [50, 200]],
    "Random forest": [dict(max_features=f, min_samples_leaf=m) for f in ["sqrt", .6] for m in [20, 60, 150]],
    "HistGradientBoosting (release)": vary(RELEASE_DAILY, dict(max_leaf_nodes=15), dict(max_leaf_nodes=5),
                                           dict(learning_rate=.03, max_iter=200), dict(learning_rate=.12),
                                           dict(min_samples_leaf=150)),
    "k-nearest neighbors": [dict(n_neighbors=k) for k in [25, 50, 100, 200, 400]] + [dict(n_neighbors=100, weights="distance")],
    "SVM (RBF)": [dict(C=c, gamma=g) for c in [.3, 1, 3] for g in ["scale", .02]],
    "Gaussian naive Bayes": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, .3],
    "MLP (2 hidden layers)": [dict(hidden_layer_sizes=h, alpha=a) for h in [(32, 16), (64, 32)] for a in [1e-4, 1e-3, 1e-2]],
}

HOURLY = {
    "Logistic regression": lambda c: scaled(LogisticRegression(C=c, max_iter=2000)),
    "Random forest": lambda c: RandomForestClassifier(n_estimators=100, max_samples=.3, n_jobs=6,
                                                      random_state=SEED, **c),
    "HistGradientBoosting (release)": lambda c: hgb(**c),
    "MLP (2 hidden layers)": lambda c: scaled(MLPClassifier(early_stopping=True, max_iter=100, batch_size=1024,
                                                            random_state=SEED, **c)),
}
HOURLY_GRID = {
    "Logistic regression": [.001, .01, .1, 1, 10, 100],
    "Random forest": [dict(max_features=f, min_samples_leaf=m) for f in ["sqrt", .3] for m in [25, 100, 400]],
    "HistGradientBoosting (release)": vary(RELEASE_HOURLY, dict(max_leaf_nodes=31), dict(max_leaf_nodes=7),
                                           dict(learning_rate=.04, max_iter=240), dict(learning_rate=.15),
                                           dict(min_samples_leaf=300)),
    "MLP (2 hidden layers)": [dict(hidden_layer_sizes=h, alpha=a) for h in [(64, 32), (128, 64)] for a in [1e-4, 1e-3, 1e-2]],
}


def size(model):
    """Parameters, or nodes for trees, or stored values for k-NN."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if isinstance(est, LogisticRegression):
        return f"{est.coef_.size + est.intercept_.size} weights"
    if isinstance(est, DecisionTreeClassifier):
        return f"1 tree, {est.tree_.node_count} nodes"
    if isinstance(est, RandomForestClassifier):
        return f"{len(est.estimators_)} trees, {sum(t.tree_.node_count for t in est.estimators_):,} nodes"
    if isinstance(est, HistGradientBoostingClassifier):
        return f"{est.n_iter_} trees, {sum(p[0].nodes.shape[0] for p in est._predictors):,} nodes"
    if isinstance(est, KNeighborsClassifier):
        return f"{est.n_samples_fit_:,} stored days"
    if isinstance(est, SVC):
        return f"{est.support_vectors_.shape[0]:,} support vectors"
    if isinstance(est, GaussianNB):
        return f"{est.theta_.size + est.var_.size} means/variances"
    if isinstance(est, MLPClassifier):
        return f"{sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_):,} weights"
    return "n/a"


# ---------------------------------------------------------------- sequence models on raw history

class CNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(72, width, 7, padding=3), nn.ReLU(),
                                  nn.Conv1d(width, width, 7, padding=3), nn.ReLU())
        self.head = nn.Linear(2 * width, 25)

    def forward(self, x):  # x: (batch, 56 days oldest->newest, 72)
        h = self.body(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h[:, :, -1]], 1))


class GRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rnn = nn.GRU(72, width, batch_first=True)
        self.head = nn.Linear(width, 25)

    def forward(self, x):
        return self.head(self.rnn(x)[1][-1])


class Transformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Linear(72, width)
        self.position = nn.Parameter(torch.zeros(1, 57, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(width, 25)

    def forward(self, x):
        h = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(x)], 1) + self.position
        return self.head(self.encoder(h)[:, 0])


SEQUENCE = {"1D-CNN": CNN, "GRU": GRU, "Transformer encoder": Transformer}
SEQUENCE_GRID = [dict(width=32, lr=1e-3), dict(width=64, lr=1e-3)]  # x 3 seeds = 6 fits per model
SEQ_SEEDS = [498, 499, 500]
MAX_MINUTES = 30
EPOCHS = 30


class TooSlow(RuntimeError):
    pass


def seq_input(grid):
    """(n, 3, 56, 24) int8, day 0 = yesterday -> (n, 56, 72) float, oldest day first."""
    return torch.from_numpy(np.ascontiguousarray(grid[:, :, ::-1].transpose(0, 2, 1, 3))).reshape(len(grid), 56, 72).float()


def seq_predict(net, grid, batch=2048):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(grid), batch):
            out.append(torch.sigmoid(net(seq_input(grid[i:i + batch]))).numpy())
    out = np.concatenate(out) if out else np.zeros((0, 25))
    return out[:, 0], out[:, 1:]


def seq_loss(logits, y, hours):
    bce = nn.functional.binary_cross_entropy_with_logits
    day_known, hour_known = ~torch.isnan(y), ~torch.isnan(hours)
    loss = bce(logits[:, 0][day_known], y[day_known], reduction="sum") / max(1, day_known.sum())
    return loss + bce(logits[:, 1:][hour_known], hours[hour_known], reduction="sum") / max(1, hour_known.sum())


def seq_fit(name, cfg, seed, grid, y, hours, fit, stop, started, epochs=None, patience=4):
    """Fit on rows `fit`, early-stop on rows `stop` (masked BCE: daily label + known hours)."""
    epochs = epochs or EPOCHS
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SEQUENCE[name](cfg["width"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    fit, stop = np.flatnonzero(fit), np.flatnonzero(stop)
    yv, hv = torch.tensor(y[stop]).float(), torch.tensor(hours[stop]).float()
    best, best_state, wait = np.inf, None, 0
    for epoch in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(fit), max(1, len(fit) // 256)):
            opt.zero_grad()
            loss = seq_loss(net(seq_input(grid[np.sort(b)])), torch.tensor(y[np.sort(b)]).float(),
                            torch.tensor(hours[np.sort(b)]).float())
            loss.backward()
            opt.step()
        net.eval()
        val = 0.
        with torch.no_grad():
            for k in np.array_split(np.arange(len(stop)), max(1, len(stop) // 2048)):
                val += float(seq_loss(net(seq_input(grid[stop[k]])), yv[k], hv[k])) * len(k) / len(stop)
        if val < best - 1e-4:
            best, best_state, wait = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
        if (time.time() - started) / 60 > MAX_MINUTES:
            raise TooSlow(f"{name} exceeded {MAX_MINUTES} minutes (epoch {epoch + 1})")
        if wait >= patience:
            break
    net.load_state_dict(best_state)
    return net, epoch + 1


def seq_size(net):
    return f"{sum(p.numel() for p in net.parameters()):,} weights"


if os.environ.get("MC_SMOKE"):  # plumbing test only: one config per model, one short epoch
    for grid in (DAILY_GRID, HOURLY_GRID):
        for k in grid:
            grid[k] = grid[k][:1]
    SEQUENCE_GRID[:], SEQ_SEEDS[:], EPOCHS = SEQUENCE_GRID[:1], SEQ_SEEDS[:1], 1
