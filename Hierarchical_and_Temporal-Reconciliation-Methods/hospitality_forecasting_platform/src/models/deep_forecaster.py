"""PyTorch residual MLP for direct multi-horizon booking-curve forecasting.

One shared network takes the horizon as an input and predicts remaining pickup as a
multiple of the recent same-weekday pickup. Trained with mixed precision on CUDA.
"""
import numpy as np
import torch
from torch import nn

from config import settings
from src.features.engineering import FEATURE_NAMES
from src.reconciliation.hierarchy import N_NODES
from src.utils.gpu_utils import amp_dtype, autocast, get_device

NODE_COL = FEATURE_NAMES.index("node")
SCALE_COL = FEATURE_NAMES.index("exp_pickup")


class Block(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        return x + self.body(x)


class Network(nn.Module):
    def __init__(self, n_features: int, width: int, blocks: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(N_NODES, 8)
        self.inp = nn.Linear(n_features + 8, width)
        self.blocks = nn.Sequential(*[Block(width, dropout) for _ in range(blocks)])
        self.out = nn.Linear(width, 1)

    def forward(self, x, node):
        z = self.blocks(self.inp(torch.cat([x, self.embed(node)], dim=1)))
        return nn.functional.softplus(self.out(z)).squeeze(1)


class DeepDemand:
    name = "deep"

    def __init__(self, device: torch.device | None = None, **overrides):
        self.device = device or get_device()
        self.cfg = {**settings.DEEP_PARAMS, **overrides}
        self.net = None
        self.mean = self.std = None
        self.final_loss = float("nan")

    def _prepare(self, x: np.ndarray):
        z = torch.from_numpy(((x - self.mean) / self.std).astype(np.float32))
        node = torch.from_numpy(x[:, NODE_COL].astype(np.int64))
        scale = torch.from_numpy((x[:, SCALE_COL] + 1.0).astype(np.float32))
        return z, node, scale

    def fit(self, x: np.ndarray, y: np.ndarray):
        torch.manual_seed(settings.SEED)
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-6
        z, node, scale = self._prepare(x)
        target = torch.from_numpy(y.astype(np.float32)) / scale
        cuda = self.device.type == "cuda"
        self.net = Network(x.shape[1], self.cfg["width"], self.cfg["blocks"],
                           self.cfg["dropout"]).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["lr"],
                                weight_decay=self.cfg["weight_decay"])
        batch, n = self.cfg["batch_size"], len(y)
        steps = self.cfg["epochs"] * ((n + batch - 1) // batch)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.cfg["lr"], total_steps=steps)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype(self.device) == torch.float16)
        loss_fn = nn.HuberLoss(delta=0.5)
        self.net.train()
        for _ in range(self.cfg["epochs"]):
            order = torch.randperm(n)
            total = 0.0
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                xb, nb, yb = z[idx], node[idx], target[idx]
                if cuda:
                    xb, nb, yb = [t.pin_memory().to(self.device, non_blocking=True) for t in (xb, nb, yb)]
                opt.zero_grad(set_to_none=True)
                with autocast(self.device):
                    loss = loss_fn(self.net(xb, nb), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                schedule.step()
                total += loss.item() * len(idx)
            self.final_loss = total / n
        return self

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        self.net.eval()
        z, node, scale = self._prepare(x)
        out = []
        for start in range(0, len(x), 65536):
            sl = slice(start, start + 65536)
            with autocast(self.device):
                pred = self.net(z[sl].to(self.device), node[sl].to(self.device))
            out.append(pred.float().cpu())
        return (torch.cat(out) * scale).numpy().astype(np.float64)

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "mean": self.mean, "std": self.std,
                    "cfg": self.cfg}, path)
