"""RNN (GRU/LSTM) regressor for close-price forecasting.

Requirements:
- class RNNRegressor(nn.Module)
- input_size = 1
- hidden_size configurable
- num_layers = 1
- rnn_type = "gru" | "lstm"
- output_size = horizon_days
- dropout configurable (default 0.0)
- utilities: set_global_seed, train_epoch, eval_epoch
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Literal

import numpy as np

try:
    import torch
    from torch import nn
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


RnnType = Literal["gru", "lstm"]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if _TORCH_IMPORT_ERROR is None:  # pragma: no cover
        torch.manual_seed(seed)
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        try:
            torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
            torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
        except Exception:
            pass


class RNNRegressor(nn.Module):
    # Snippet for search:
    # class RNNRegressor(nn.Module): def __init__(self, input_size: int, hidden_size: int, horizon: int, rnn_type: str = "gru"):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        horizon: int,
        rnn_type: str = "gru",
        *,
        dropout: float = 0.0,
    ) -> None:
        if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
            raise RuntimeError(f"PyTorch is required for RNNRegressor but failed to import: {_TORCH_IMPORT_ERROR}")

        super().__init__()

        if input_size != 1:
            raise ValueError("input_size must be 1 (close-only feature)")
        if hidden_size < 1:
            raise ValueError("hidden_size must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")

        rt = str(rnn_type).strip().lower()
        if rt not in ("gru", "lstm"):
            raise ValueError('rnn_type must be "gru" or "lstm"')

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.horizon = horizon
        self.rnn_type: RnnType = "gru" if rt == "gru" else "lstm"

        rnn_cls = nn.GRU if self.rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,  # ignored for num_layers=1
        )

        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        # x: (batch, seq_len, 1) -> y: (batch, horizon)
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.head(last)


@dataclass(frozen=True)
class EpochLoss:
    epoch: int
    train_loss: float
    val_loss: float


def train_epoch(
    *,
    model: "nn.Module",
    optimizer: "torch.optim.Optimizer",
    loss_fn: "nn.Module",
    x: "torch.Tensor",
    y: "torch.Tensor",
    batch_size: int,
) -> float:
    model.train()
    n = int(x.shape[0])
    if n == 0:
        raise ValueError("Empty training split")

    total = 0.0
    count = 0
    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size]
        yb = y[start : start + batch_size]
        optimizer.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        count += 1
    return total / max(count, 1)


@torch.no_grad()
def eval_epoch(
    *,
    model: "nn.Module",
    loss_fn: "nn.Module",
    x: "torch.Tensor",
    y: "torch.Tensor",
    batch_size: int,
) -> float:
    model.eval()
    n = int(x.shape[0])
    if n == 0:
        raise ValueError("Empty validation split")

    total = 0.0
    count = 0
    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size]
        yb = y[start : start + batch_size]
        pred = model(xb)
        loss = loss_fn(pred, yb)
        total += float(loss.item())
        count += 1
    return total / max(count, 1)
