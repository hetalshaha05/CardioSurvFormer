"""The two base models: CatBoost (Cox) and TabTransformer (Cox).
Both output a log-hazard score: higher = higher risk of death."""
import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostRegressor
from .config import CONTINUOUS, BINARY, LOG_COLS, SEED

torch.set_num_threads(2)


# ---------------- CatBoost ----------------
def fit_catboost(X, time, event, seed=SEED):
    """CatBoost's built-in Cox objective. Censored patients get a negative time label."""
    label = np.where(event == 1, time, -time)
    model = CatBoostRegressor(loss_function="Cox", iterations=300, learning_rate=0.03, depth=3,
                              l2_leaf_reg=5, random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
    model.fit(X, label)
    return model


def score_catboost(model, X):
    return model.predict(X, prediction_type="RawFormulaVal")


# ---------------- TabTransformer ----------------
class Prep:
    """Turns a patient table into tensors. Mean/std come from the training data only."""
    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def _cont(self, X):
        c = X[CONTINUOUS].astype(float).copy()
        for k in LOG_COLS:
            c[k] = np.log1p(c[k])
        return c.to_numpy()

    def fit(self, X):
        c = self._cont(X)
        self.mean, self.std = c.mean(0), c.std(0) + 1e-8
        return self

    def transform(self, X):
        cont = (self._cont(X) - self.mean) / self.std
        cat = X[BINARY].to_numpy().astype(int)
        return torch.tensor(cont, dtype=torch.float32), torch.tensor(cat, dtype=torch.long)


class TabTransformer(nn.Module):
    """Categorical columns become tokens, a transformer lets them interact, and the
    result is joined with the numeric columns and passed through a small MLP."""
    def __init__(self, n_cont=len(CONTINUOUS), n_cat=len(BINARY), d=16, heads=2, layers=2, dropout=0.1):
        super().__init__()
        self.cat_emb = nn.Embedding(n_cat * 2, d)      # one embedding per (column, value)
        self.col_emb = nn.Embedding(n_cat, d)          # tells the model which column a token is
        block = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(n_cont)
        self.mlp = nn.Sequential(nn.Linear(n_cat * d + n_cont, 64), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.register_buffer("offset", torch.arange(n_cat) * 2)

    def forward(self, cont, cat):
        tokens = self.cat_emb(cat + self.offset) + self.col_emb.weight
        h = self.encoder(tokens).flatten(1)
        return self.mlp(torch.cat([h, self.norm(cont)], dim=1)).squeeze(1)


def cox_loss(risk, time, event):
    """Negative Cox partial log-likelihood (sorted by time so risk sets are cumulative)."""
    order = torch.argsort(time, descending=True)
    r, e = risk[order], event[order]
    return -((r - torch.logcumsumexp(r, 0)) * e).sum() / e.sum().clamp(min=1)


def fit_tabtransformer(X, time, event, seeds=(0, 1, 2), epochs=30, lr=2e-3, weight_decay=1e-2):
    """Trains a few networks with different seeds; their scores are averaged for stability."""
    prep = Prep().fit(X)
    cont, cat = prep.transform(X)
    t, e = torch.tensor(time, dtype=torch.float32), torch.tensor(event, dtype=torch.float32)
    nets = []
    for s in seeds:
        torch.manual_seed(s)
        net = TabTransformer()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            cox_loss(net(cont, cat), t, e).backward()
            opt.step()
        nets.append(net.eval())
    return {"prep": prep, "nets": nets}


def score_tabtransformer(model, X):
    cont, cat = model["prep"].transform(X)
    with torch.no_grad():
        return np.mean([n(cont, cat).numpy() for n in model["nets"]], axis=0)


def save_tabtransformer(model, path):
    torch.save({"mean": model["prep"].mean.tolist(), "std": model["prep"].std.tolist(),
                "states": [n.state_dict() for n in model["nets"]]}, path)


def load_tabtransformer(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    nets = []
    for st in blob["states"]:
        net = TabTransformer()
        net.load_state_dict(st)
        nets.append(net.eval())
    return {"prep": Prep(np.array(blob["mean"]), np.array(blob["std"])), "nets": nets}
