"""TabM (Yandex Research, ICLR 2025) wrapped as a scikit-learn classifier.

TabM is an MLP that makes several predictions per row (a cheap "ensemble" inside one model).
The wrapper lets it sit in the same pipeline as the other models: scaling -> SMOTE -> model,
and be tuned with RandomizedSearchCV.

It needs PyTorch and the `tabm` package, which are optional:   uv sync --extra tabm
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def tabm_is_available() -> bool:
    """True if PyTorch and the tabm package can be imported."""
    try:
        import tabm  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


class TabMClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier built on `tabm.TabM` (all inputs are treated as numbers)."""

    def __init__(
        self,
        n_blocks: int = 2,
        d_block: int = 256,
        dropout: float = 0.1,
        k: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 3e-4,
        epochs: int = 15,
        batch_size: int = 1024,
        pos_weight: float = 1.0,
        random_state: int = 42,
    ):
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.k = k
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.pos_weight = pos_weight
        self.random_state = random_state

    def fit(self, X, y):
        try:
            import tabm
            import torch
        except ImportError as error:
            raise ImportError(
                "TabM needs PyTorch and the tabm package. Install them with: uv sync --extra tabm"
            ) from error

        torch.manual_seed(self.random_state)
        # Train on the GPU if there is one; the fitted model is moved back to the CPU at the end.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X = torch.as_tensor(np.asarray(X, dtype=np.float32)).to(device)
        y = torch.as_tensor(np.asarray(y, dtype=np.float32)).to(device)
        self.classes_ = np.array([0, 1])

        self.model_ = tabm.TabM.make(
            n_num_features=X.shape[1],
            d_out=1,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            dropout=self.dropout,
            k=self.k,
        ).to(device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(float(self.pos_weight), device=device)
        )

        generator = torch.Generator().manual_seed(self.random_state)
        self.model_.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(X), generator=generator).to(device)
            for start in range(0, len(X), self.batch_size):
                idx = order[start : start + self.batch_size]
                logits = self.model_(X[idx]).squeeze(-1)  # (batch, k)
                # Every one of the k predictions is trained against the same label.
                loss = loss_fn(logits, y[idx, None].expand_as(logits))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.model_.cpu().eval()
        return self

    def predict_proba(self, X):
        import torch

        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        probs = []
        with torch.no_grad():
            for start in range(0, len(X), 8192):
                logits = self.model_(X[start : start + 8192]).squeeze(-1)  # (batch, k)
                probs.append(torch.sigmoid(logits).mean(dim=1))  # average the k predictions
        p = torch.cat(probs).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
