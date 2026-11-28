"""NVIDIA Kumo-Tabular (2026) wrapped as a scikit-learn classifier.

Kumo-Tabular is a tabular foundation model: it is NOT trained on our data. It is given labeled
example rows (the "context") and predicts new rows in one forward pass, the way an LLM answers
from examples in its prompt. So `fit` only picks and stores the context rows, and
`predict_proba` runs the pretrained model.

It was pretrained on tables of up to 60,000 rows and 100 columns, so the context is a sample of
the training data: every fraud row (up to half the context) plus random normal rows. The test set
is never sampled. No SMOTE is used for this model (see train.py): synthetic frauds would end up
in the context as if they were real examples.

Needs PyTorch and NVIDIA's `structured-data-models` package:   uv sync --extra kumo
Uses an NVIDIA GPU if there is one (e.g. Google Colab T4), otherwise the CPU (slow).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def kumo_is_available() -> bool:
    """True if PyTorch and the structured-data-models package can be imported."""
    try:
        import sdm  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def sample_context(
    y: np.ndarray, max_rows: int, seed: int = 42, max_fraud_share: float = 0.5
) -> np.ndarray:
    """Row indices for the context: all frauds (capped at `max_fraud_share`), then normals."""
    y = np.asarray(y)
    if len(y) <= max_rows:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y == 1)
    normal_idx = np.flatnonzero(y == 0)
    max_fraud = int(max_rows * max_fraud_share)
    if len(fraud_idx) > max_fraud:
        fraud_idx = rng.choice(fraud_idx, max_fraud, replace=False)
    n_normal = min(max_rows - len(fraud_idx), len(normal_idx))
    keep = np.concatenate([fraud_idx, rng.choice(normal_idx, n_normal, replace=False)])
    return np.sort(keep)


class KumoTabularClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier built on `sdm.models.KumoTabular` (in-context learning, no training)."""

    def __init__(
        self,
        size: str = "medium",
        max_context: int = 30_000,
        num_estimators: int = 4,
        query_batch_size: int = 2048,
        pretrained: bool = True,
        random_state: int = 42,
    ):
        self.size = size
        self.max_context = max_context
        self.num_estimators = num_estimators
        self.query_batch_size = query_batch_size
        self.pretrained = pretrained
        self.random_state = random_state

    def fit(self, X, y):
        if not kumo_is_available():
            raise ImportError(
                "Kumo-Tabular needs PyTorch and structured-data-models. "
                "Install them with: uv sync --extra kumo"
            )
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64)
        keep = sample_context(y, self.max_context, self.random_state)
        self.x_context_ = X[keep]
        self.y_context_ = y[keep]
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self._runtime = None  # the loaded model; built on first predict
        return self

    def _model(self):
        """Load the pretrained model once and give it the context (cached for later calls)."""
        if getattr(self, "_runtime", None) is None:
            import torch
            from sdm.models import KumoTabular

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = KumoTabular(
                task="classification", size=self.size, pretrained=self.pretrained, device=device
            )
            model.eval()
            model.fit(
                torch.as_tensor(self.x_context_, device=device),
                torch.as_tensor(self.y_context_[:, None], device=device),
                num_estimators=self.num_estimators,
                generator=torch.Generator(device=device).manual_seed(self.random_state),
            )
            self._runtime = (model, device)
        return self._runtime

    def predict_proba(self, X):
        import torch
        from sdm import Stype

        model, device = self._model()
        X = np.asarray(X, dtype=np.float32)
        fraud_probs = []
        for start in range(0, len(X), self.query_batch_size):
            batch = torch.as_tensor(X[start : start + self.query_batch_size], device=device)
            out = model.predict(batch)
            scores = out.numerical.float().cpu().numpy()  # [rows, classes]
            # The class columns are named after the labels, in no fixed order ("1","0" happens).
            names = [str(c) for c in out.columns[Stype.numerical]]
            fraud_probs.append(scores[:, names.index("1")])
        p = np.concatenate(fraud_probs) if fraud_probs else np.zeros(0, dtype=np.float32)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def __getstate__(self):
        # Don't save the loaded model in joblib files (it is downloaded again when needed).
        state = self.__dict__.copy()
        state["_runtime"] = None
        return state
